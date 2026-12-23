"""Unit tests for from-scratch Grad-CAM attribution generator."""

from __future__ import annotations

import base64

import numpy as np
import pytest
import torch

from src.config import NEU_CLASSES
from src.gradcam import GradCAM
from src.model import DefectClassifier


@pytest.mark.parametrize("model_name", ["resnet18", "mobilenet_v3_small"])
def test_gradcam_shape_and_range(model_name: str) -> None:
    model = DefectClassifier(num_classes=len(NEU_CLASSES), model_name=model_name, pretrained=False)
    model.eval()

    x = torch.randn(1, 3, 224, 224)
    original_rgb = np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8)

    with GradCAM(model, model.target_layer) as cam:
        result, logits = cam.generate(x, original_rgb, alpha=0.45, activation_threshold=0.5)

    assert logits.shape == (1, len(NEU_CLASSES))
    assert result.heatmap.shape == (224, 224)
    assert result.heatmap.dtype == np.float32
    assert float(result.heatmap.min()) >= 0.0
    assert float(result.heatmap.max()) <= 1.0
    assert result.overlay_rgb.shape == (224, 224, 3)
    assert result.side_by_side_rgb.shape == (224, 448, 3)
    assert 0 <= result.peak_x < 224
    assert 0 <= result.peak_y < 224
    assert 0.0 <= result.activated_area_pct <= 100.0

    # Ensure valid base64 PNG payloads
    assert len(base64.b64decode(result.overlay_base64)) > 100
    assert len(base64.b64decode(result.side_by_side_base64)) > 100


def test_gradcam_rejects_bad_batch_size() -> None:
    model = DefectClassifier(num_classes=len(NEU_CLASSES), model_name="resnet18", pretrained=False)
    original_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    with GradCAM(model, model.target_layer) as cam:
        with pytest.raises(ValueError, match="Expected input_tensor shape"):
            cam.generate(torch.randn(2, 3, 224, 224), original_rgb)
