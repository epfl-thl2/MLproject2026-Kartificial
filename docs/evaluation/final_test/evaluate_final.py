"""Run the frozen Kartificial v3 validation and independent test evaluation."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import sys


RELEASE = "4542065c7db1cd9398c4bd69c6b67b6e3eb3d55d"
TEST_MANIFEST_SHA = "55b92bfb7b435c552409bc7d147568007d87dde5f2e533e742444d2183f48fe6"
TEST_TRACKS = {
    "Dragon Driftway", "Excitebike Arena", "GCN Yoshi Circuit",
    "Mute City", "Hyrule Circuit", "GCN Sherbet Land",
}
V3_LABELS = {"gauche": "LEFT", "tout_droit": "STRAIGHT", "droite": "RIGHT"}
NAMES = (
    "always_straight", "resnet18_hard", "resnet18_soft3", "resnet18_mirror",
    "ft3_43_mirror", "dino_no_mirror", "d3",
)
ARCHIVED_VALIDATION = {
    "resnet18_hard": (2663, 0.663749774141749),
    "resnet18_soft3": (2754, 0.6815827355136118),
    "resnet18_mirror": (2918, 0.7225681212606304),
    "ft3_43_mirror": (3128, 0.7890682292135535),
    "dino_no_mirror": (3106, 0.7861569466248822),
    "d3": (3122, 0.7902976372301597),
}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_split(manifest, split, n, tracks):
    require(len(manifest) == n and all(row["split"] == split for row in manifest),
            f"Unexpected {split} labels or row count")
    require(len({row["image_path"] for row in manifest}) == n, f"Duplicate {split} image")
    require(len({row["piste"] for row in manifest}) == tracks, f"Unexpected {split} track count")
    require(all(row["label"] in V3_LABELS.values() for row in manifest), f"Invalid {split} class")


def check_producer(manifests, dataset_root):
    wanted = {row["image_path"]: row for manifest in manifests for row in manifest}
    confirmed = set()
    for original in rows(dataset_root / "labels.csv"):
        image = original["image"].strip()
        if image not in wanted:
            continue
        row = wanted[image]
        require(image not in confirmed, "Duplicate image in producer labels")
        require(V3_LABELS[original["label"].strip().lower()] == row["label"],
                "Producer label mismatch")
        require(all(original[key].strip() == row[key] for key in ("piste", "course", "coupe"))
                and original["video"].strip() == row["video_id"]
                and Decimal(original["angle"]) == Decimal(row["angle"]),
                "Producer capture, track or angle mismatch")
        path = Path(image)
        require(not path.is_absolute() and ".." not in path.parts, "Nonportable crop path")
        require((dataset_root / path).is_file(), "A required producer crop is missing")
        confirmed.add(image)
    require(confirmed == wanted.keys(), "Producer labels do not cover the manifests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Use a new aggregate output path")
    release = args.release.resolve()
    git = ["git", "-C", str(release)]
    require(subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() == RELEASE,
            "Use the published release commit frozen in the protocol")
    subprocess.run(git + [
        "diff", "--exit-code", "HEAD", "--", "ml", "models", "demo_try/live_demo.py",
        "reproduction/v3",
    ], check=True, stdout=subprocess.DEVNULL)
    sys.path.insert(0, str(release))

    import numpy as np
    from PIL import Image
    import PIL
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    import torch
    import torchvision
    from torch.utils.data import DataLoader
    from ml.d3 import D3, load_individual
    from ml.d3.assets import assets, checkpoint
    from ml.d3.evaluate import metrics
    from ml.d3.model import CLASSES, MIRROR, SEEDS, combine
    from ml.d3.preprocess import preprocess_crop
    from ml.dataset import MarioKartDataset
    from ml.predict import MarioKartPredictor

    torch.set_num_threads(4)
    require(torch.cuda.is_available(), "The frozen evaluation uses CUDA FP32")
    val_path = release / "reproduction/v3/val.csv"
    train = rows(release / "reproduction/v3/train.csv")
    val = rows(val_path)
    check_split(train, "train", 25343, 29)
    check_split(val, "val", 3897, 6)
    require(Counter(row["label"] for row in train).most_common(1)[0][0] == "STRAIGHT",
            "The training-majority baseline must be STRAIGHT")
    require(sha(args.test_manifest) == TEST_MANIFEST_SHA, "Historical test manifest hash mismatch")
    params = {
        "release_commit": RELEASE, "evaluator_sha256": sha(Path(__file__)),
        "validation_manifest_sha256": sha(val_path),
        "test_manifest_sha256": TEST_MANIFEST_SHA,
        "producer_labels_sha256": sha(args.dataset_root / "labels.csv"),
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "torchvision": torchvision.__version__, "numpy": np.__version__, "pillow": PIL.__version__,
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "hashes": {
            path.name: sha(path)
            for path in (*assets(args.assets, download=False), *(checkpoint(seed) for seed in SEEDS))
        },
    }
    expected_hashes = dict(re.findall(
        r"`(spatial-v3-[^ `]+\.pt)` \| `([a-f0-9]{64})`",
        (release / "models/README.md").read_text(encoding="utf-8"),
    ))
    resnet_names = [f"spatial-v3-seed{seed}.pt" for seed in (42, 43, 44, 45)]
    resnet_names.append("spatial-v3-soft3-seed45.pt")
    for name in resnet_names:
        actual = sha(release / "models" / name)
        require(actual == expected_hashes[name], f"ResNet18 checksum mismatch: {name}")
        params["hashes"][name] = actual

    d3 = D3.load(device="cuda", assets_dir=args.assets, download=False)
    live = load_individual(43, device="cuda", assets_dir=args.assets, download=False)
    resnets = [MarioKartPredictor(release / "models" / name, device="cuda") for name in resnet_names]
    require(all(m.mask_kart and [m.label_to_id[label] for label in CLASSES] == [0, 1, 2]
                for m in resnets),
            "Unexpected ResNet18 mask or class order")

    def summarize(manifest, predictions):
        truth = [row["label"] for row in manifest]
        decisions = [CLASSES[index] for index in predictions]
        result = metrics(truth, decisions)
        cm = confusion_matrix(truth, decisions, labels=CLASSES)
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, decisions, labels=CLASSES, zero_division=0,
        )
        require(cm.tolist() == result["confusion"], "Confusion matrix verification failed")
        require(result["correct"] == int(cm.trace()) and result["n"] == int(cm.sum()),
                "Confusion matrix totals are inconsistent")
        require(abs(result["accuracy"] - np.mean(np.array(truth) == decisions)) < 1e-12,
                "Accuracy verification failed")
        require(abs(result["macro_f1"] - f1.mean()) < 1e-12, "Macro-F1 verification failed")
        for i, label in enumerate(CLASSES):
            m = result["per_class"][label]
            require(m["support"] == support[i] and np.allclose(
                [m["precision"], m["recall"], m["f1"]], [precision[i], recall[i], f1[i]],
                rtol=0, atol=1e-12), "Per-class verification failed")
        require(sum(result[key] for key in ("false_turns", "missed_turns", "opposite_turns"))
                == result["n"] - result["correct"], "Direction errors do not sum to total")
        return result

    @torch.inference_mode()
    def evaluate(manifest, path, split):
        results = {name: [] for name in NAMES}
        for i, row in enumerate(manifest, start=1):
            source = "nml" if row["video_id"].startswith("nml") else "ghosts"
            with Image.open(args.dataset_root / row["image_path"]) as image:
                require(image.size == (448, 314), "Unexpected original road crop geometry")
                x = preprocess_crop(image, source=source).unsqueeze(0).to("cuda")
            mirrored = x.flip(-1)
            a, b = d3(torch.cat((x, mirrored))).split(1, dim=1)
            scores = ((live(x).softmax(-1) + live(mirrored).softmax(-1)[:, MIRROR]) / 2)
            results["ft3_43_mirror"].append(int(scores.argmax()))
            results["dino_no_mirror"].append(int(a.softmax(-1).mean(0).argmax()))
            results["d3"].append(int(combine(a, b).argmax()))
            if i % 1000 == 0:
                print(f"{split} DINOv2 {i}/{len(manifest)}", flush=True)

        reference = resnets[0]
        dataset = MarioKartDataset(path, args.dataset_root, split=split,
                                   transform=reference.transform, mask_kart=True)
        require([r["image_path"] for r in dataset.rows] == [r["image_path"] for r in manifest],
                "Unexpected ResNet18 image order")
        for x, _ in DataLoader(dataset, batch_size=32):
            x = x.to("cuda")
            original = [m.model(x).softmax(-1) for m in resnets]
            mirror = [m.model(x.flip(-1)).softmax(-1)[:, MIRROR] for m in resnets[:4]]
            ensemble = torch.stack([p for pair in zip(original[:4], mirror) for p in pair]).mean(0)
            results["resnet18_hard"].extend(original[3].argmax(dim=-1).tolist())
            results["resnet18_soft3"].extend(original[4].argmax(dim=-1).tolist())
            results["resnet18_mirror"].extend(ensemble.argmax(dim=-1).tolist())
        results["always_straight"] = [CLASSES.index("STRAIGHT")] * len(manifest)

        tracks = defaultdict(list)
        for index, row in enumerate(manifest):
            tracks[row["piste"]].append(index)
        output = {}
        for name, predictions in results.items():
            aggregate = summarize(manifest, predictions)
            by_track = {
                track: summarize([manifest[i] for i in indexes], [predictions[i] for i in indexes])
                for track, indexes in sorted(tracks.items())
            }
            require(np.array_equal(np.sum([v["confusion"] for v in by_track.values()], axis=0),
                                   aggregate["confusion"]), "Circuit matrices do not sum to global")
            output[name] = {"global": aggregate, "by_circuit": by_track}
        return output

    print("Frozen model hashes verified. Replaying validation.", flush=True)
    check_producer([val], args.dataset_root)
    validation = evaluate(val, val_path, "val")
    for name, (correct, f1) in ARCHIVED_VALIDATION.items():
        score = validation[name]["global"]
        require(abs(score["correct"] - correct) <= 2 and abs(score["macro_f1"] - f1) <= .001,
                f"{name} validation differs materially from the archive")
    print("Validation gate passed. Opening the historical test manifest.", flush=True)
    test = rows(args.test_manifest)
    check_split(test, "test", 6178, 6)
    require({row["piste"] for row in test} == TEST_TRACKS, "Historical test circuit mismatch")
    seen_images = set()
    seen_tracks = set()
    for manifest in (train, val, test):
        paths = {row["image_path"] for row in manifest}
        tracks = {row["piste"] for row in manifest}
        require(not (paths & seen_images or tracks & seen_tracks), "Overlap across v3 splits")
        seen_images.update(paths)
        seen_tracks.update(tracks)
    check_producer([test], args.dataset_root)
    test_result = evaluate(test, args.test_manifest, "test")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump({
            "protocol": params, "validation_archive": ARCHIVED_VALIDATION,
            "validation": validation, "test": test_result,
        }, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print("Aggregate metrics written. No model files were changed.", flush=True)


if __name__ == "__main__":
    main()
