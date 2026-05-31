from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import torch
from rich.console import Console
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import ExperimentConfig, ProjectConfig
from .evaluate import collect_predictions, plot_training_curves, save_prediction_artifacts
from .models import build_resnet18, count_parameters, set_backbone_trainable
from .utils import device as get_device
from .utils import save_json, set_seed


console = Console()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in tqdm(loader, leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return {"loss": total_loss / total, "accuracy": correct / total}


def train_experiment(
    cfg: ProjectConfig,
    experiment: ExperimentConfig,
    loaders: dict[str, DataLoader],
    class_names: list[str],
) -> dict[str, float]:
    set_seed(cfg.seed)
    run_dir = cfg.output_dir / experiment.name
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = get_device()

    model = build_resnet18(num_classes=len(class_names), pretrained=experiment.pretrained).to(dev)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    use_amp = cfg.mixed_precision and dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    started = time.time()

    console.rule(f"Training {experiment.name}")
    console.print({"device": str(dev), "pretrained": experiment.pretrained, **params})

    for epoch in range(1, cfg.epochs + 1):
        if experiment.pretrained and cfg.freeze_backbone_epochs > 0:
            set_backbone_trainable(model, trainable=epoch > cfg.freeze_backbone_epochs)

        train_metrics = run_epoch(model, loaders["train"], criterion, optimizer, dev, scaler, use_amp)
        val_metrics = run_epoch(model, loaders["val"], criterion, None, dev, None, use_amp)
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(record)
        console.print(record)

        torch.save(
            {
                "model_state": model.state_dict(),
                "class_names": class_names,
                "config": cfg.__dict__ | {"experiments": [e.__dict__ for e in cfg.experiments]},
                "experiment": experiment.__dict__,
                "epoch": epoch,
            },
            run_dir / "last_model.pt",
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "class_names": class_names,
                    "config": cfg.__dict__ | {"experiments": [e.__dict__ for e in cfg.experiments]},
                    "experiment": experiment.__dict__,
                    "epoch": epoch,
                },
                run_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= cfg.patience:
            console.print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dir / "history.csv", index=False)
    plot_training_curves(history_df, run_dir / "training_curves.png")

    checkpoint = torch.load(run_dir / "best_model.pt", map_location=dev, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    predictions = collect_predictions(model, loaders["test"], dev)
    test_metrics = save_prediction_artifacts(run_dir, predictions, class_names, prefix="test")
    summary = {
        **test_metrics,
        "best_epoch": best_epoch,
        "training_seconds": round(time.time() - started, 2),
        "pretrained": experiment.pretrained,
    }
    save_json(summary, run_dir / "metrics.json")
    return summary


def train_all(cfg: ProjectConfig, loaders: dict[str, DataLoader], class_names: list[str]) -> dict[str, dict[str, float]]:
    results = {}
    for experiment in cfg.experiments:
        results[experiment.name] = train_experiment(cfg, experiment, loaders, class_names)
    return results

