"""Join the shipped train and validation manifests for the ResNet18 trainer."""

import argparse
import csv
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).parent / "v3"


def extract_open_crops(archive, destination, paths):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source, TemporaryDirectory(dir=destination.parent) as folder:
        members = {}
        for info in source.infolist():
            _, sep, suffix = info.filename.rpartition("/images/")
            relative = "images/" + suffix if sep else info.filename
            if relative in paths:
                if relative in members:
                    raise ValueError(f"Duplicate path in v3 archive: {relative}")
                members[relative] = info
        if missing := paths - members.keys():
            raise ValueError(f"Archive is missing {len(missing)} train/validation crops")

        staging = Path(folder) / "v3"
        for relative, info in members.items():
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(info) as image, target.open("xb") as output:
                copyfileobj(image, output)
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, help="Extract only approved train/val crops")
    parser.add_argument("--dataset-root", type=Path, help="New output directory for extracted crops")
    args = parser.parse_args()
    if (args.archive is None) != (args.dataset_root is None):
        parser.error("--archive and --dataset-root are required together")
    if args.output.exists():
        raise FileExistsError(args.output)
    datasets = {}
    tracks = {}
    for split in ("train", "val"):
        with (ROOT / f"{split}.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fields = reader.fieldnames
            rows = list(reader)
        if not rows or any(row["split"] != split for row in rows):
            raise ValueError(f"Unexpected rows in {split}.csv")
        datasets[split] = rows
        tracks[split] = {row["track"] for row in rows}
    if tracks["train"] & tracks["val"]:
        raise ValueError("Track overlap between train and validation")
    if args.archive is not None:
        paths = {row["image_path"] for rows in datasets.values() for row in rows}
        extract_open_crops(args.archive, args.dataset_root, paths)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rows in datasets.values():
            writer.writerows(rows)


if __name__ == "__main__":
    main()
