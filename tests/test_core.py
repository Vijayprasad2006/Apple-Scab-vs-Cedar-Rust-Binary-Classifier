from pathlib import Path

import torch

from apple_leaf_classifier.config import load_config
from apple_leaf_classifier.evaluate import compute_metrics
from apple_leaf_classifier.models import build_resnet18


def test_config_loads() -> None:
    cfg = load_config(Path("configs/resnet18_binary.yaml"))
    assert cfg.image_size == 224
    assert set(cfg.class_map.values()) == {"Apple___Apple_scab", "Apple___Cedar_apple_rust"}


def test_model_forward_shape() -> None:
    model = build_resnet18(num_classes=2, pretrained=False)
    output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 2)


def test_binary_metrics() -> None:
    y_true = torch.tensor([0, 1, 0, 1]).numpy()
    y_pred = torch.tensor([0, 1, 1, 1]).numpy()
    y_prob = torch.tensor([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.1, 0.9]]).numpy()
    metrics = compute_metrics(y_true, y_pred, y_prob, ["Apple___Apple_scab", "Apple___Cedar_apple_rust"])
    assert 0 <= metrics["accuracy"] <= 1
    assert "roc_auc_Apple___Apple_scab" in metrics
    assert "roc_auc_Apple___Cedar_apple_rust" in metrics
