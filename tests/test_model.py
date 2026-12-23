"""Unit tests for DefectClassifier and checkpoint save/load."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.config import NEU_CLASSES
from src.model import DefectClassifier, load_model, save_checkpoint


@pytest.mark.parametrize("model_name", ["resnet18", "mobilenet_v3_small"])
def test_model_forward_shape(model_name: str) -> None:
    model = DefectClassifier(
        num_classes=len(NEU_CLASSES),
        model_name=model_name,
        pretrained=False,
    )
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (2, len(NEU_CLASSES))


def test_checkpoint_roundtrip_and_fallback(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "best_defect_model.pt"
    model = DefectClassifier(num_classes=len(NEU_CLASSES), model_name="resnet18", pretrained=False)
    save_checkpoint(model, ckpt_path, class_names=NEU_CLASSES, metrics={"val_f1": 0.91}, epoch=3)

    loaded, classes, ok = load_model(
        checkpoint_path=ckpt_path,
        model_name="resnet18",
        pretrained=False,
        device="cpu",
    )
    assert ok is True
    assert classes == list(NEU_CLASSES)
    assert isinstance(loaded, DefectClassifier)

    fallback_model, fb_classes, fb_ok = load_model(
        checkpoint_path=tmp_path / "does_not_exist.pt",
        model_name="mobilenet_v3_small",
        pretrained=False,
        device="cpu",
    )
    assert fb_ok is False
    assert fb_classes == list(NEU_CLASSES)
    assert fallback_model.model_name == "mobilenet_v3_small"


def test_invalid_backbone_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported model_name"):
        DefectClassifier(model_name="unknown_arch", pretrained=False)
