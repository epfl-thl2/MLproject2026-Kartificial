"""Download, verify or use the historical D3 weights."""

import argparse
import json
from pathlib import Path
import torch
from PIL import Image

from . import D3
from .assets import assets, checkpoint
from .model import SEEDS
from .video import predict_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="Fetch and verify all model files")
    for kind in ("image", "video"):
        job = commands.add_parser(kind)
        job.add_argument("input", type=Path)
        job.add_argument("--source", choices=("ghosts", "nml"), required=True)
        job.add_argument("--geometry", choices=("auto", "reference", "fullscreen", "crop"), default="auto")
        if kind == "video":
            job.add_argument("--csv", type=Path, required=True)
            job.add_argument("--annotated", type=Path)
            job.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.command == "fetch":
        paths = (*assets(args.assets_dir), *(checkpoint(seed) for seed in SEEDS))
        print("\n".join(f"Verified {path.name} ({path.stat().st_size} bytes)" for path in paths))
        return
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = D3.load(assets_dir=args.assets_dir, device=args.device)
    if args.command == "image":
        with Image.open(args.input) as image:
            print(json.dumps(model.predict(image, source=args.source, geometry=args.geometry), indent=2))
    else:
        count = predict_video(model, args.input, source=args.source, geometry=args.geometry,
                              csv_path=args.csv, annotated=args.annotated, ffmpeg=args.ffmpeg)
        print(f"Exported {count} predictions at 5 Hz")


if __name__ == "__main__":
    main()
