from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import ProjectConfig
from .utils import IMAGE_EXTENSIONS


def find_class_dir(raw_root: Path, class_name: str) -> Path:
    matches = [path for path in raw_root.rglob(class_name) if path.is_dir()]
    if not matches:
        raise FileNotFoundError(f"Could not find class directory '{class_name}' under {raw_root}")
    return matches[0]


def collect_images(class_dir: Path) -> list[Path]:
    files = [path for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        raise FileNotFoundError(f"No images found in {class_dir}")
    return sorted(files)


def prepare_dataset(cfg: ProjectConfig) -> dict[str, dict[str, int]]:
    cfg.processed_data_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, int]] = {}

    for source_class, target_class in cfg.class_map.items():
        class_dir = find_class_dir(cfg.raw_data_dir, source_class)
        images = collect_images(class_dir)
        if cfg.max_images_per_class:
            images = images[: int(cfg.max_images_per_class)]

        labels = [target_class] * len(images)
        train_paths, temp_paths = train_test_split(
            images,
            train_size=cfg.split["train"],
            random_state=cfg.seed,
            shuffle=True,
            stratify=labels,
        )
        temp_labels = [target_class] * len(temp_paths)
        val_fraction_of_temp = cfg.split["val"] / (cfg.split["val"] + cfg.split["test"])
        val_paths, test_paths = train_test_split(
            temp_paths,
            train_size=val_fraction_of_temp,
            random_state=cfg.seed,
            shuffle=True,
            stratify=temp_labels,
        )

        split_paths = {"train": train_paths, "val": val_paths, "test": test_paths}
        summary[target_class] = {}
        for split_name, paths in split_paths.items():
            destination = cfg.processed_data_dir / split_name / target_class
            destination.mkdir(parents=True, exist_ok=True)
            for image_path in paths:
                target = destination / image_path.name
                if not target.exists():
                    shutil.copy2(image_path, target)
            summary[target_class][split_name] = len(paths)

    return summary


def build_transforms(cfg: ProjectConfig, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((cfg.image_size + 32, cfg.image_size + 32)),
                transforms.RandomResizedCrop(cfg.image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.15),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
                transforms.ToTensor(),
                transforms.Normalize(cfg.mean, cfg.std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(cfg.mean, cfg.std),
        ]
    )


def make_dataloaders(cfg: ProjectConfig) -> tuple[dict[str, DataLoader], list[str]]:
    datasets_by_split = {
        "train": datasets.ImageFolder(cfg.processed_data_dir / "train", transform=build_transforms(cfg, True)),
        "val": datasets.ImageFolder(cfg.processed_data_dir / "val", transform=build_transforms(cfg, False)),
        "test": datasets.ImageFolder(cfg.processed_data_dir / "test", transform=build_transforms(cfg, False)),
    }
    class_names = datasets_by_split["train"].classes
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            num_workers=cfg.num_workers,
            pin_memory=True,
        )
        for split, dataset in datasets_by_split.items()
    }
    return loaders, class_names


def inspect_processed_dataset(root: Path) -> dict[str, Counter]:
    result: dict[str, Counter] = {}
    for split in ("train", "val", "test"):
        split_dir = root / split
        result[split] = Counter()
        if not split_dir.exists():
            continue
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                result[split][class_dir.name] = len(collect_images(class_dir))
    return result


def verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False

