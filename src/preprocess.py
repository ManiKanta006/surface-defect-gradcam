"""Automatic phone-photo preprocessing for surface defect inference."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

BLUR_VARIANCE_THRESHOLD = 100.0
GLARE_PIXEL_THRESHOLD = 250
GLARE_PCT_THRESHOLD = 5.0


@dataclass(frozen=True)
class PreprocessResult:
    """Processed image and non-blocking diagnostic metadata."""

    image_bgr: np.ndarray
    image_rgb: np.ndarray
    warnings: list[str]
    applied_steps: list[str]
    blur_variance: float
    glare_pct: float


def preprocess_surface_image(
    image_bgr: np.ndarray,
    auto_crop: bool = True,
    to_grayscale: bool = True,
    normalize_lighting: bool = True,
) -> PreprocessResult:
    """Normalize raw phone photos to better match the NEU grayscale metal domain.

    Steps (all optional):
    1. Square center-crop (`auto_crop`): extracts largest centered square.
    2. Lighting normalization (`normalize_lighting`): CLAHE (clipLimit=2.0,
       tileGridSize=(8, 8)) on the LAB luminance channel.
    3. Grayscale alignment (`to_grayscale`): converts to grayscale and back to
       3-channel BGR so it matches the NEU grayscale distribution expected by ResNet-18.
    4. Non-blocking quality check: Laplacian blur variance and blown-out glare %.
    """
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim < 2:
        raise ValueError("Input image must be a non-empty numpy array.")

    if image_bgr.ndim == 2:
        img = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.shape[2] == 4:
        img = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    else:
        img = image_bgr.copy()

    applied_steps: list[str] = []

    # 1. Square center-crop
    h, w = img.shape[:2]
    if auto_crop and h != w:
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        img = img[y0 : y0 + side, x0 : x0 + side]
        applied_steps.append("center_crop")

    # Non-blocking glare / blur checks on the cropped luminance channel
    gray_for_checks = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray_for_checks, cv2.CV_64F).var())
    glare_pct = float((gray_for_checks >= GLARE_PIXEL_THRESHOLD).mean() * 100.0)

    warnings: list[str] = []
    if glare_pct >= GLARE_PCT_THRESHOLD:
        warnings.append(
            f"High glare detected ({glare_pct:.1f}% blown-out pixels) — diffuse light recommended"
        )
    if blur_variance < BLUR_VARIANCE_THRESHOLD:
        warnings.append(
            f"Image appears slightly blurry (sharpness {blur_variance:.1f})"
        )

    # 2. Lighting normalization via CLAHE on luminance channel
    if normalize_lighting:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        applied_steps.append("clahe_lighting")

    # 3. Grayscale alignment back to 3-channel BGR/RGB
    if to_grayscale:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        applied_steps.append("grayscale_align")

    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return PreprocessResult(
        image_bgr=img,
        image_rgb=image_rgb,
        warnings=warnings,
        applied_steps=applied_steps,
        blur_variance=round(blur_variance, 2),
        glare_pct=round(glare_pct, 2),
    )
