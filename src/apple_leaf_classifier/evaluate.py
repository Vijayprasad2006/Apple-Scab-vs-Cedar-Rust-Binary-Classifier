from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader

from .utils import save_json


@torch.inference_mode()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    y_prob: list[np.ndarray] = []
    image_paths: list[str] = []

    for inputs, labels in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1)
        predictions = probabilities.argmax(dim=1)

        y_true.extend(labels.cpu().numpy().tolist())
        y_pred.extend(predictions.cpu().numpy().tolist())
        y_prob.extend(probabilities.cpu().numpy())

    dataset = getattr(loader, "dataset", None)
    if hasattr(dataset, "samples"):
        image_paths = [str(path) for path, _ in dataset.samples]

    return {
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
        "y_prob": np.asarray(y_prob),
        "image_path": np.asarray(image_paths),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, class_names: list[str]) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    for class_index, class_name in enumerate(class_names):
        binary_truth = (y_true == class_index).astype(int)
        metrics[f"roc_auc_{class_name}"] = float(roc_auc_score(binary_truth, y_prob[:, class_index]))
    return metrics


def save_prediction_artifacts(
    output_dir: Path,
    predictions: dict[str, np.ndarray],
    class_names: list[str],
    prefix: str = "test",
) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = predictions["y_true"]
    y_pred = predictions["y_pred"]
    y_prob = predictions["y_prob"]
    metrics = compute_metrics(y_true, y_pred, y_prob, class_names)

    rows = []
    paths = predictions.get("image_path", np.asarray([]))
    for idx, (truth, pred, probs) in enumerate(zip(y_true, y_pred, y_prob)):
        row = {
            "image_path": str(paths[idx]) if len(paths) == len(y_true) else "",
            "true_label": class_names[int(truth)],
            "pred_label": class_names[int(pred)],
        }
        row.update({f"prob_{name}": float(probs[i]) for i, name in enumerate(class_names)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / f"{prefix}_predictions.csv", index=False)

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(output_dir / f"{prefix}_classification_report.csv")
    save_json(metrics, output_dir / f"{prefix}_metrics.json")

    plot_confusion_matrix(y_true, y_pred, class_names, output_dir / f"{prefix}_confusion_matrix.png")
    roc_points = plot_roc_curves(y_true, y_prob, class_names, output_dir / f"{prefix}_roc_curves.png")
    roc_points.to_csv(output_dir / f"{prefix}_roc_points.csv", index=False)
    return metrics


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_roc_curves(y_true: np.ndarray, y_prob: np.ndarray, class_names: list[str], path: Path) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(7, 5))
    rows = []
    for class_index, class_name in enumerate(class_names):
        binary_truth = (y_true == class_index).astype(int)
        fpr, tpr, thresholds = roc_curve(binary_truth, y_prob[:, class_index])
        auc_value = roc_auc_score(binary_truth, y_prob[:, class_index])
        ax.plot(fpr, tpr, label=f"{class_name} AUC={auc_value:.3f}")
        rows.extend(
            {
                "class_name": class_name,
                "false_positive_rate": float(fp),
                "true_positive_rate": float(tp),
                "threshold": float(threshold),
                "auc": float(auc_value),
            }
            for fp, tp, threshold in zip(fpr, tpr, thresholds)
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Per-Class ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return pd.DataFrame(rows)


def plot_training_curves(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(history["epoch"], history["train_accuracy"], label="train")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
