from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.table import Table

from .config import load_config
from .data import inspect_processed_dataset, make_dataloaders, prepare_dataset
from .gradcam import create_gradcam
from .predict import predict_image
from .utils import load_json, save_json, set_seed
from .train import train_all


console = Console()


def command_prepare(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    summary = prepare_dataset(cfg)
    console.print(summary)


def command_inspect(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    counts = inspect_processed_dataset(cfg.processed_data_dir)
    table = Table(title="Processed Dataset")
    table.add_column("Split")
    table.add_column("Class")
    table.add_column("Images", justify="right")
    for split, counter in counts.items():
        for class_name, count in counter.items():
            table.add_row(split, class_name, str(count))
    console.print(table)


def command_train_all(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    loaders, class_names = make_dataloaders(cfg)
    results = train_all(cfg, loaders, class_names)
    console.print(results)
    command_compare(args)


def command_compare(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    rows = []
    for experiment in cfg.experiments:
        metrics_path = cfg.output_dir / experiment.name / "metrics.json"
        if metrics_path.exists():
            row = {"experiment": experiment.name, **load_json(metrics_path)}
            rows.append(row)

    if not rows:
        raise SystemExit("No metrics found. Run train-all first.")

    df = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.output_dir / "comparison.csv", index=False)

    comparison = {"runs": rows}
    if {"scratch", "imagenet"}.issubset(set(df["experiment"])):
        scratch_acc = float(df.loc[df["experiment"] == "scratch", "accuracy"].iloc[0])
        imagenet_acc = float(df.loc[df["experiment"] == "imagenet", "accuracy"].iloc[0])
        comparison["accuracy_gap_imagenet_minus_scratch"] = imagenet_acc - scratch_acc
    save_json(comparison, cfg.output_dir / "comparison.json")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["experiment"], df["accuracy"], color=["#2f6f73", "#cc7a3d"][: len(df)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("ResNet18 Accuracy Comparison")
    ax.grid(axis="y", alpha=0.25)
    for idx, value in enumerate(df["accuracy"]):
        ax.text(idx, value + 0.015, f"{value:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "accuracy_gap.png", dpi=180)
    plt.close(fig)

    console.print(df)
    if "accuracy_gap_imagenet_minus_scratch" in comparison:
        console.print(
            f"Accuracy gap, ImageNet - Scratch: {comparison['accuracy_gap_imagenet_minus_scratch']:.4f}"
        )


def command_predict(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    result = predict_image(Path(args.checkpoint), Path(args.image), cfg)
    console.print(result)


def command_explain(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    result = create_gradcam(Path(args.checkpoint), Path(args.image), cfg, Path(args.output))
    console.print(result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Apple scab vs cedar apple rust classifier")
    parser.add_argument("--config", default="configs/resnet18_binary.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare").set_defaults(func=command_prepare)
    subparsers.add_parser("inspect").set_defaults(func=command_inspect)
    subparsers.add_parser("train-all").set_defaults(func=command_train_all)
    subparsers.add_parser("compare").set_defaults(func=command_compare)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--image", required=True)
    predict_parser.set_defaults(func=command_predict)

    explain_parser = subparsers.add_parser("explain")
    explain_parser.add_argument("--checkpoint", required=True)
    explain_parser.add_argument("--image", required=True)
    explain_parser.add_argument("--output", default="runs/apple_scab_vs_cedar_rust/gradcam.png")
    explain_parser.set_defaults(func=command_explain)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
