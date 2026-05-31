from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import resize

from .config import ProjectConfig
from .data import build_transforms
from .models import build_resnet18
from .utils import device as get_device


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activations)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _module: torch.nn.Module, _inputs: tuple[torch.Tensor], output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradients(
        self,
        _module: torch.nn.Module,
        _grad_input: tuple[torch.Tensor],
        grad_output: tuple[torch.Tensor],
    ) -> None:
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()

    def __call__(self, image_tensor: torch.Tensor, class_index: int | None = None) -> tuple[np.ndarray, int, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)
        probabilities = torch.softmax(logits, dim=1)
        target_index = int(probabilities.argmax(dim=1).item()) if class_index is None else class_index
        logits[:, target_index].sum().backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations and gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze(0)
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / cam.max().clamp_min(1e-8)
        return cam.cpu().numpy(), target_index, probabilities.squeeze(0).detach().cpu().numpy()


def create_gradcam(checkpoint_path: Path, image_path: Path, cfg: ProjectConfig, output_path: Path) -> dict[str, str | float]:
    dev = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_resnet18(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    model.to(dev)
    model.eval()

    with Image.open(image_path) as image:
        rgb = image.convert("RGB")

    transform = build_transforms(cfg, train=False)
    tensor = transform(rgb).unsqueeze(0).to(dev)
    cam = GradCAM(model, model.layer4[-1])
    try:
        heatmap, pred_idx, probabilities = cam(tensor)
    finally:
        cam.close()

    heatmap_tensor = torch.from_numpy(heatmap).unsqueeze(0)
    heatmap_resized = resize(heatmap_tensor, [rgb.height, rgb.width]).squeeze(0).numpy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(rgb)
    ax.imshow(heatmap_resized, cmap="jet", alpha=0.42)
    ax.set_title(f"{class_names[pred_idx]} ({probabilities[pred_idx]:.3f})")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return {
        "image_path": str(image_path),
        "output_path": str(output_path),
        "prediction": class_names[pred_idx],
        "confidence": float(probabilities[pred_idx]),
    }

