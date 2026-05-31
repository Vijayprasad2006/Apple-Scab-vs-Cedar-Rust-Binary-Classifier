from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .config import ProjectConfig
from .data import build_transforms
from .models import build_resnet18
from .utils import device as get_device


def predict_image(checkpoint_path: Path, image_path: Path, cfg: ProjectConfig) -> dict[str, float | str]:
    dev = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    class_names = checkpoint["class_names"]
    pretrained = bool(checkpoint.get("experiment", {}).get("pretrained", False))
    model = build_resnet18(num_classes=len(class_names), pretrained=False if pretrained else False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(dev)
    model.eval()

    transform = build_transforms(cfg, train=False)
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(dev)

    with torch.inference_mode():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    result: dict[str, float | str] = {
        "image_path": str(image_path),
        "prediction": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
    }
    result.update({f"prob_{name}": float(probs[idx]) for idx, name in enumerate(class_names)})
    return result

