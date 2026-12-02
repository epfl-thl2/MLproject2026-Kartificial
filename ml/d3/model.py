"""The E04 FT3 model and E05 shared-prefix inference, in FP32."""

from copy import deepcopy
import importlib
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from . import assets as model_assets
from .preprocess import preprocess_crop, road_crop

CLASSES = ("LEFT", "STRAIGHT", "RIGHT")
SEEDS = (42, 43, 44, 45)
MIRROR = (2, 1, 0)
PREFIX_BLOCKS = 8


def backbone(assets_dir=None, download=True):
    archive, weights = model_assets.assets(assets_dir, download)
    revision = model_assets.manifest()["source_revision"]
    package = f"{archive.resolve()}/dinov2-{revision}"
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, package)
    try:
        factory = importlib.import_module("dinov2.hub.backbones")
    finally:
        sys.path.remove(package)
    if not str(Path(factory.__file__)).replace("\\", "/").startswith(package.replace("\\", "/") + "/"):
        raise RuntimeError("Another DINOv2 installation is already imported. Start a fresh Python process for D3.")
    model = factory.dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    if (model.embed_dim, len(model.blocks), model.num_register_tokens) != (384, 12, 0):
        raise ValueError("Unexpected DINOv2 architecture")
    return model.requires_grad_(False).eval()


def head():
    return nn.Sequential(nn.Linear(2304, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 3))


def apply_delta(blocks, classifier, seed):
    payload = torch.load(model_assets.checkpoint(seed), map_location="cpu", weights_only=True)
    by_index = {f"blocks.{i+PREFIX_BLOCKS}.{k}": p for i, b in enumerate(blocks) for k, p in b.state_dict().items()}
    if payload["seed"] != seed or set(by_index) != payload["backbone"].keys():
        raise ValueError(f"FT3 seed {seed} does not match the expected suffix")
    with torch.no_grad():
        for key, value in by_index.items():
            item = payload["backbone"][key]
            if item.shape != value.shape or item.dtype != value.dtype:
                raise ValueError(f"Unexpected FT3 tensor for {key}")
            value.copy_(item)
    classifier.load_state_dict(payload["head"], strict=True)


def spatial_pool(tokens):
    patches = tokens[:, 1:].transpose(1, 2).reshape(len(tokens), 384, 16, 16)
    return F.adaptive_avg_pool2d(patches, (2, 3)).flatten(1)


def through_blocks(tokens, blocks):
    for block in blocks:
        tokens = block(tokens)
    return tokens


class FT3(nn.Module):
    """A complete editable model with official stem, all 12 blocks and MLP."""

    def __init__(self, base, classifier):
        super().__init__()
        self.backbone = base
        self.head = classifier

    def encode(self, images):
        tokens = self.backbone.prepare_tokens_with_masks(images)
        tokens = through_blocks(tokens, self.backbone.blocks)
        return spatial_pool(self.backbone.norm(tokens))

    def forward(self, images):
        return self.head(self.encode(images))

    def set_trainable(self, blocks=4, *, embeddings=False, norm=False):
        if type(blocks) is not int or not 0 <= blocks <= len(self.backbone.blocks):
            raise ValueError("blocks must be between 0 and 12")
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks[len(self.backbone.blocks)-blocks:]:
            block.requires_grad_(True)
        self.backbone.norm.requires_grad_(norm)
        self.backbone.patch_embed.requires_grad_(embeddings)
        self.backbone.pos_embed.requires_grad_(embeddings)
        self.backbone.cls_token.requires_grad_(embeddings)
        self.head.requires_grad_(True)
        return self


@torch.inference_mode(False)
def load_individual(seed, *, assets_dir=None, device="cpu", download=True):
    base, classifier = backbone(assets_dir, download), head()
    apply_delta(base.blocks[PREFIX_BLOCKS:], classifier, seed)
    return FT3(base, classifier).set_trainable().to(device).eval()


def combine(original, mirrored):
    """Convert per-seed logits to the historical uniform TTA probabilities."""
    return ((original.softmax(-1) + mirrored[..., MIRROR].softmax(-1)) * .5).mean(0)


class D3(nn.Module):
    """Compute the common prefix once for the batched original and mirror."""

    def __init__(self, base, suffixes, heads):
        super().__init__()
        self.stem = base
        self.suffixes = nn.ModuleList(suffixes)
        self.heads = nn.ModuleList(heads)

    @classmethod
    def load(cls, *, assets_dir=None, device="cpu", download=True):
        base = backbone(assets_dir, download)
        suffixes, heads = [], []
        for seed in SEEDS:
            blocks, classifier = deepcopy(base.blocks[PREFIX_BLOCKS:]), head()
            apply_delta(blocks, classifier, seed)
            suffixes.append(blocks)
            heads.append(classifier)
        base.blocks = base.blocks[:PREFIX_BLOCKS]
        return cls(base, suffixes, heads).requires_grad_(False).to(device).eval()

    def forward(self, images):
        tokens = self.stem.prepare_tokens_with_masks(images)
        prefix = through_blocks(tokens, self.stem.blocks)
        return torch.stack([classifier(spatial_pool(self.stem.norm(through_blocks(prefix, blocks))))
                            for blocks, classifier in zip(self.suffixes, self.heads, strict=True)])

    @torch.inference_mode()
    def probabilities(self, images):
        images = images.to(self.stem.cls_token.device, dtype=torch.float32)
        original, mirrored = self(torch.cat((images, images.flip(-1)))).split(len(images), dim=1)
        return combine(original, mirrored)

    def predict(self, image, *, source, geometry="auto"):
        crop = image if geometry == "crop" else road_crop(image, geometry)
        scores = self.probabilities(preprocess_crop(crop, source=source).unsqueeze(0))[0].tolist()
        return {"label": CLASSES[max(range(len(scores)), key=scores.__getitem__)],
                "probabilities": dict(zip(CLASSES, scores, strict=True))}

    def stream(self, timestamped_images, *, source, geometry="auto"):
        """Emit at most one result per 200 ms tick, without buffering future frames."""
        last_time, last_tick = -1., -1
        for timestamp, image in timestamped_images:
            if not (0 <= timestamp < float("inf")) or timestamp < last_time:
                raise ValueError("Frame timestamps must be finite, nonnegative and nondecreasing")
            last_time = timestamp
            tick = int(timestamp * 5 + 1e-9)
            if tick != last_tick:
                last_tick = tick
                yield {"timestamp_s": timestamp, **self.predict(image, source=source, geometry=geometry)}
