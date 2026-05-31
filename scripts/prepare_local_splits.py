from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


CLASSES = ("Apple___Apple_scab", "Apple___Cedar_apple_rust")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def images_for_class(raw_dir: Path, class_name: str) -> list[Path]:
    class_dir = raw_dir / class_name
    if not class_dir.exists():
        raise SystemExit(f"Missing class folder: {class_dir}")
    images = sorted(path for path in class_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"No images found in {class_dir}")
    return images


def copy_split(paths: list[Path], output_dir: Path, split: str, class_name: str) -> None:
    destination = output_dir / split / class_name
    destination.mkdir(parents=True, exist_ok=True)
    for source in paths:
        shutil.copy2(source, destination / source.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local train/val/test splits without external packages.")
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/apple_scab_vs_cedar_rust"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    summary: dict[str, dict[str, int]] = {}

    for class_name in CLASSES:
        images = images_for_class(args.raw, class_name)
        rng.shuffle(images)
        total = len(images)
        train_end = int(total * 0.70)
        val_end = train_end + int(total * 0.15)
        splits = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }
        summary[class_name] = {}
        for split, paths in splits.items():
            copy_split(paths, args.output, split, class_name)
            summary[class_name][split] = len(paths)

    print("Prepared splits:")
    for class_name, counts in summary.items():
        print(f"  {class_name}: train={counts['train']} val={counts['val']} test={counts['test']}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()

