"""Unit tests for sliding-window / patch-grid surface defect scanner."""

from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image

from src.config import NEU_CLASSES
from src.dataset import build_transforms
from src.gradcam import GradCAM
from src.model import DefectClassifier
from src.preprocess import preprocess_surface_image
from src.scanner import scan_image_patches


def _make_textured_with_background(h: int = 400, w: int = 600) -> np.ndarray:
    """Create a uniform background image with a high-texture defect patch in the center."""
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    rng = np.random.default_rng(123)
    patch = rng.integers(20, 230, size=(180, 180, 3), dtype=np.uint8)
    img[110:290, 210:390] = patch
    return img


def test_scanner_tile_count_bounds_and_gradcam() -> None:
    model = DefectClassifier(num_classes=len(NEU_CLASSES), model_name="resnet18", pretrained=False)
    model.eval()
    _, eval_tf = build_transforms(224)
    img = _make_textured_with_background(400, 600)

    with GradCAM(model, model.target_layer) as cam:
        res = scan_image_patches(
            image_bgr=img,
            model=model,
            gradcam=cam,
            preprocess_fn=preprocess_surface_image,
            class_names=NEU_CLASSES,
            eval_transform=eval_tf,
            device=torch.device("cpu"),
            grid_size=3,
            overlap=0.2,
            min_confidence=0.0,  # ensure untrained model selects winning tile
        )

    assert len(res.tiles) == 9
    for t in res.tiles:
        x1, y1, x2, y2 = t["bbox"]
        assert 0 <= x1 < x2 <= 600
        assert 0 <= y1 < y2 <= 400

    assert res.status == "defect_detected"
    assert res.predicted_class in NEU_CLASSES
    assert res.winning_bbox is not None
    assert res.winning_crop_base64 is not None
    assert res.winning_gradcam_base64 is not None

    # Verify decoded Grad-CAM overlay is a valid 224x224 RGB PNG
    cam_bytes = base64.b64decode(res.winning_gradcam_base64)
    with Image.open(io.BytesIO(cam_bytes)) as cam_img:
        assert cam_img.size == (224, 224)

    assert len(base64.b64decode(res.annotated_full_image_base64)) > 100


def test_scanner_flags_flat_uniform_image_as_background() -> None:
    model = DefectClassifier(num_classes=len(NEU_CLASSES), model_name="resnet18", pretrained=False)
    model.eval()
    _, eval_tf = build_transforms(224)
    flat = np.full((360, 360, 3), 180, dtype=np.uint8)

    with GradCAM(model, model.target_layer) as cam:
        res = scan_image_patches(
            image_bgr=flat,
            model=model,
            gradcam=cam,
            preprocess_fn=preprocess_surface_image,
            class_names=NEU_CLASSES,
            eval_transform=eval_tf,
            device=torch.device("cpu"),
            grid_size=2,
            overlap=0.2,
            min_confidence=0.60,
        )

    assert len(res.tiles) == 4
    assert all(t["is_background"] for t in res.tiles)
    assert res.status == "no_clear_defect"
    assert res.winning_bbox is None
    assert res.winning_gradcam_base64 is None
