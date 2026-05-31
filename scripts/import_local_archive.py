from __future__ import annotations

import argparse
import shutil
import zipfile
from collections import Counter
from pathlib import Path


CLASS_ALIASES = {
    "Apple Scab": "Apple___Apple_scab",
    "Apple___Apple_scab": "Apple___Apple_scab",
    "Cedar Apple Rust": "Apple___Cedar_apple_rust",
    "Apple___Cedar_apple_rust": "Apple___Cedar_apple_rust",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a local Apple disease archive into data/raw.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    if not args.archive.exists():
        raise SystemExit(f"Archive not found: {args.archive}")

    args.output.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()

    with zipfile.ZipFile(args.archive) as zf:
        for entry in zf.infolist():
            if entry.is_dir():
                continue
            source_path = Path(entry.filename)
            if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            source_class = next((part for part in source_path.parts if part in CLASS_ALIASES), None)
            if source_class is None:
                continue

            target_class = CLASS_ALIASES[source_class]
            target_path = args.output / target_class / source_path.name
            target_path.parent.mkdir(parents=True, exist_ok=True)

            with zf.open(entry) as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            counts[target_class] += 1

    if not counts:
        raise SystemExit("No Apple scab or cedar apple rust images were found in the archive.")

    print("Imported images:")
    for class_name, count in sorted(counts.items()):
        print(f"  {class_name}: {count}")
    print(f"Output: {args.output.resolve()}")


if __name__ == "__main__":
    main()

