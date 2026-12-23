"""PyTorch surface defect classifier with checkpoint save/load helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision import models

from src.config import NEU_CLASSES

SUPPORTED_BACKBONES = ("resnet18", "mobilenet_v3_small")


class DefectClassifier(nn.Module):
    """Lightweight CNN classifier supporting resnet18 and mobilenet_v3_small."""

    def __init__(
        self,
        num_classes: int = len(NEU_CLASSES),
        model_name: str = "resnet18",
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        name = model_name.strip().lower()
        if name not in SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported model_name '{model_name}'. Choose from {SUPPORTED_BACKBONES}."
            )
        self.model_name = name
        self.num_classes = num_classes

        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
            in_features = backbone.fc.in_features
            backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
            self.backbone = backbone
            self.target_layer: nn.Module = self.backbone.layer4[-1]
        else:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            backbone = models.mobilenet_v3_small(weights=weights)
            in_features = backbone.classifier[-1].in_features
            backbone.classifier[-1] = nn.Linear(in_features, num_classes)
            self.backbone = backbone
            self.target_layer = self.backbone.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def save_checkpoint(
    model: DefectClassifier,
    checkpoint_path: Path | str,
    class_names: Sequence[str],
    metrics: dict[str, Any] | None = None,
    epoch: int | None = None,
) -> Path:
    """Save model state dict and metadata to disk."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_name": model.model_name,
        "num_classes": model.num_classes,
        "class_names": list(class_names),
        "state_dict": model.state_dict(),
        "metrics": metrics or {},
        "epoch": epoch,
    }
    torch.save(payload, path)
    return path


def load_model(
    checkpoint_path: Path | str | None = None,
    model_name: str = "resnet18",
    class_names: Sequence[str] = NEU_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
    device: torch.device | str = "cpu",
) -> tuple[DefectClassifier, list[str], bool]:
    """Load DefectClassifier from checkpoint, falling back gracefully if missing."""
    torch_device = torch.device(device)
    ckpt_path = Path(checkpoint_path) if checkpoint_path else None

    if ckpt_path is not None and ckpt_path.is_file():
        checkpoint = torch.load(ckpt_path, map_location=torch_device, weights_only=True)
        resolved_name = checkpoint.get("model_name", model_name)
        resolved_classes = list(checkpoint.get("class_names", class_names))
        model = DefectClassifier(
            num_classes=len(resolved_classes),
            model_name=resolved_name,
            pretrained=False,
            dropout=dropout,
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.to(torch_device)
        model.eval()
        return model, resolved_classes, True

    # Graceful fallback: initialize without custom trained checkpoint
    model = DefectClassifier(
        num_classes=len(class_names),
        model_name=model_name,
        pretrained=pretrained,
        dropout=dropout,
    )
    model.to(torch_device)
    model.eval()
    return model, list(class_names), False
