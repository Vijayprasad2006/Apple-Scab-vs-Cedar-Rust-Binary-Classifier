from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    pretrained: bool


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    seed: int
    raw_data_dir: Path
    processed_data_dir: Path
    output_dir: Path
    class_map: dict[str, str]
    split: dict[str, float]
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    epochs: int
    batch_size: int
    num_workers: int
    learning_rate: float
    weight_decay: float
    label_smoothing: float
    patience: int
    mixed_precision: bool
    freeze_backbone_epochs: int
    experiments: list[ExperimentConfig]
    max_images_per_class: int | None = None


def load_config(path: str | Path) -> ProjectConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    project = raw["project"]
    image = raw["image"]
    training = raw["training"]
    debug = raw.get("debug", {})
    experiments = [
        ExperimentConfig(name=name, pretrained=bool(values["pretrained"]))
        for name, values in raw["experiments"].items()
        if values.get("enabled", True)
    ]

    return ProjectConfig(
        name=project["name"],
        seed=int(project["seed"]),
        raw_data_dir=Path(project["raw_data_dir"]),
        processed_data_dir=Path(project["processed_data_dir"]),
        output_dir=Path(project["output_dir"]),
        class_map=dict(raw["classes"]),
        split={k: float(v) for k, v in raw["split"].items()},
        image_size=int(image["size"]),
        mean=tuple(float(x) for x in image["mean"]),
        std=tuple(float(x) for x in image["std"]),
        epochs=int(training["epochs"]),
        batch_size=int(training["batch_size"]),
        num_workers=int(training["num_workers"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        label_smoothing=float(training["label_smoothing"]),
        patience=int(training["patience"]),
        mixed_precision=bool(training["mixed_precision"]),
        freeze_backbone_epochs=int(training["freeze_backbone_epochs"]),
        experiments=experiments,
        max_images_per_class=debug.get("max_images_per_class"),
    )

