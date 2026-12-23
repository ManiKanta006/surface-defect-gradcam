"""Unit tests for phone-photo surface image preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocess import preprocess_surface_image


def test_center_crop_non_square_image() -> None:
    img = np.random.randint(40, 180, size=(300, 500, 3), dtype=np.uint8)
    result = preprocess_surface_image(
        img,
        auto_crop=True,
        to_grayscale=False,
        normalize_lighting=False,
    )
    assert result.image_bgr.shape == (300, 300, 3)
    assert result.image_rgb.shape == (300, 300, 3)
    assert "center_crop" in result.applied_steps


def test_grayscale_alignment_makes_channels_equal() -> None:
    # Strongly colored BGR patch
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[:, :, 0] = 30
    img[:, :, 1] = 120
    img[:, :, 2] = 210
    result = preprocess_surface_image(
        img,
        auto_crop=False,
        to_grayscale=True,
        normalize_lighting=False,
    )
    assert result.image_bgr.shape == (200, 200, 3)
    assert np.array_equal(result.image_bgr[:, :, 0], result.image_bgr[:, :, 1])
    assert np.array_equal(result.image_bgr[:, :, 1], result.image_bgr[:, :, 2])
    assert "grayscale_align" in result.applied_steps


def test_clahe_preserves_shape() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(30, 190, size=(240, 320, 3), dtype=np.uint8)
    result = preprocess_surface_image(
        img,
        auto_crop=True,
        to_grayscale=True,
        normalize_lighting=True,
    )
    assert result.image_bgr.shape == (240, 240, 3)
    assert result.image_rgb.shape == (240, 240, 3)
    assert result.applied_steps == ["center_crop", "clahe_lighting", "grayscale_align"]


def test_glare_warning_on_overexposed_image() -> None:
    img = np.full((224, 224, 3), 255, dtype=np.uint8)
    result = preprocess_surface_image(
        img,
        auto_crop=True,
        to_grayscale=True,
        normalize_lighting=True,
    )
    assert result.glare_pct >= 99.0
    assert any("glare" in w.lower() for w in result.warnings)


def test_invalid_empty_image_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        preprocess_surface_image(np.array([], dtype=np.uint8))
