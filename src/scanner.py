"""Sliding-window / overlapping patch-grid defect scanner with selective Grad-CAM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from src.gradcam import GradCAM, encode_rgb_to_base64_png
from src.preprocess import PreprocessResult

# Lightweight texture thresholds to skip blank walls / desks / uniform backgrounds
MIN_TILE_STD = 10.0
MIN_CANNY_EDGE_DENSITY = 0.004


@dataclass(frozen=True)
class TileResult:
    row: int
    col: int
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    predicted_class: str
    confidence: float
    is_background: bool


@dataclass(frozen=True)
class ScanResult:
    status: str  # "defect_detected" | "no_clear_defect"
    predicted_class: str | None
    confidence: float
    winning_bbox: tuple[int, int, int, int] | None
    tiles: list[dict]
    warnings: list[str]
    annotated_full_image_base64: str
    winning_crop_base64: str | None
    winning_gradcam_base64: str | None


def _compute_overlapping_grid(
    height: int,
    width: int,
    grid_size: int = 3,
    overlap: float = 0.2,
) -> list[tuple[int, int, int, int, int, int]]:
    """Return list of (row, col, x1, y1, x2, y2) covering the full image.

    Tiles are square where possible (bounded by min(height, width)) and clamped
    strictly inside [0, width] x [0, height].
    """
    overlap = float(np.clip(overlap, 0.0, 0.5))
    tile_w = width / (grid_size - overlap * (grid_size - 1))
    tile_h = height / (grid_size - overlap * (grid_size - 1))
    side = int(round(min(tile_w, tile_h)))
    side = max(1, min(side, width, height))

    if grid_size == 1:
        x_starts = [(width - side) // 2]
        y_starts = [(height - side) // 2]
    else:
        x_starts = [
            int(round(col * (width - side) / (grid_size - 1))) for col in range(grid_size)
        ]
        y_starts = [
            int(round(row * (height - side) / (grid_size - 1))) for row in range(grid_size)
        ]

    boxes: list[tuple[int, int, int, int, int, int]] = []
    for r, y1 in enumerate(y_starts):
        for c, x1 in enumerate(x_starts):
            x2 = min(x1 + side, width)
            y2 = min(y1 + side, height)
            x1_clamped = max(0, x2 - side)
            y1_clamped = max(0, y2 - side)
            boxes.append((r, c, x1_clamped, y1_clamped, x2, y2))
    return boxes


def _is_low_texture_background(tile_bgr: np.ndarray) -> bool:
    """Detect flat/uniform background tiles using pixel std dev and Canny edge density."""
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    std_val = float(gray.std())
    if std_val < MIN_TILE_STD:
        return True
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float((edges > 0).mean())
    return edge_density < MIN_CANNY_EDGE_DENSITY


def _draw_annotated_image(
    image_bgr: np.ndarray,
    tiles: Sequence[TileResult],
    winning_tile: TileResult | None,
) -> np.ndarray:
    """Render faint grid outlines for scanned tiles and highlight the winning defect box."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness_base = max(1, min(h, w) // 350)

    # Faint outlines for all scanned tiles
    for t in tiles:
        x1, y1, x2, y2 = t.bbox
        color = (90, 96, 110) if t.is_background else (140, 185, 220)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, thickness_base, cv2.LINE_AA)

    if winning_tile is not None:
        x1, y1, x2, y2 = winning_tile.bbox
        box_color = (129, 185, 16)  # emerald in BGR (#10b981)
        box_thick = max(2, thickness_base * 3)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), box_color, box_thick, cv2.LINE_AA)

        label = f"{winning_tile.predicted_class} ({winning_tile.confidence * 100:.1f}%)"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(h, w) / 900.0)
        text_thick = max(1, int(round(font_scale * 2)))
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thick)
        ty = y1 - 8 if y1 - th - 12 >= 0 else y1 + th + 12
        tx = max(4, min(x1, w - tw - 12))
        cv2.rectangle(
            canvas,
            (tx - 4, ty - th - 4),
            (tx + tw + 6, ty + baseline + 4),
            (15, 17, 21),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (tx, ty),
            font,
            font_scale,
            box_color,
            text_thick,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def scan_image_patches(
    image_bgr: np.ndarray,
    model: torch.nn.Module,
    gradcam: GradCAM,
    preprocess_fn: Callable[..., PreprocessResult],
    class_names: Sequence[str],
    eval_transform: Callable[[Image.Image], torch.Tensor],
    device: torch.device,
    grid_size: int = 3,
    overlap: float = 0.2,
    min_confidence: float = 0.60,
    to_grayscale: bool = True,
    normalize_lighting: bool = True,
    image_size: int = 224,
    overlay_alpha: float = 0.45,
    activation_threshold: float = 0.50,
) -> ScanResult:
    """Slice a full photo into overlapping square tiles and classify in one batch.

    Grad-CAM is executed only on the highest-confidence non-background tile for speed.
    """
    if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim < 2:
        raise ValueError("Input image must be a non-empty numpy array.")

    h, w = image_bgr.shape[:2]
    grid_boxes = _compute_overlapping_grid(h, w, grid_size=grid_size, overlap=overlap)

    preprocessed_tiles: list[PreprocessResult] = []
    batch_tensors: list[torch.Tensor] = []
    bg_flags: list[bool] = []
    warnings: list[str] = []

    for _r, _c, x1, y1, x2, y2 in grid_boxes:
        raw_tile = image_bgr[y1:y2, x1:x2]
        is_bg = _is_low_texture_background(raw_tile)
        bg_flags.append(is_bg)

        prep = preprocess_fn(
            raw_tile,
            auto_crop=False,
            to_grayscale=to_grayscale,
            normalize_lighting=normalize_lighting,
        )
        preprocessed_tiles.append(prep)
        pil_tile = Image.fromarray(prep.image_rgb, mode="RGB")
        batch_tensors.append(eval_transform(pil_tile))

    # Single batched forward pass across all tiles
    batch = torch.stack(batch_tensors, dim=0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()

    tiles: list[TileResult] = []
    candidates: list[tuple[int, TileResult]] = []

    for idx, (r, c, x1, y1, x2, y2) in enumerate(grid_boxes):
        row_probs = probs[idx]
        pred_idx = int(np.argmax(row_probs))
        conf = float(row_probs[pred_idx])
        is_bg = bg_flags[idx]
        tile_res = TileResult(
            row=r,
            col=c,
            bbox=(x1, y1, x2, y2),
            predicted_class=str(class_names[pred_idx]),
            confidence=round(conf, 4),
            is_background=is_bg,
        )
        tiles.append(tile_res)
        if not is_bg:
            candidates.append((idx, tile_res))

    # Pick highest-confidence non-background tile above threshold
    winning_idx: int | None = None
    winning_tile: TileResult | None = None
    if candidates:
        candidates.sort(key=lambda item: item[1].confidence, reverse=True)
        best_idx, best_tile = candidates[0]
        if best_tile.confidence >= min_confidence:
            winning_idx = best_idx
            winning_tile = best_tile
            # Surface any glare/blur warnings from the winning tile
            warnings.extend(preprocessed_tiles[best_idx].warnings)
    else:
        warnings.append("All scanned tiles appeared flat/low-texture (background)")

    if winning_tile is not None and winning_idx is not None:
        win_prep = preprocessed_tiles[winning_idx]
        pil_win = Image.fromarray(win_prep.image_rgb, mode="RGB")
        win_rgb_resized = np.array(
            pil_win.resize((image_size, image_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        win_tensor = batch_tensors[winning_idx].unsqueeze(0).to(device)
        cam_result, _ = gradcam.generate(
            input_tensor=win_tensor,
            original_rgb=win_rgb_resized,
            alpha=overlay_alpha,
            activation_threshold=activation_threshold,
        )
        status = "defect_detected"
        pred_class: str | None = winning_tile.predicted_class
        confidence = winning_tile.confidence
        winning_bbox: tuple[int, int, int, int] | None = winning_tile.bbox
        winning_crop_b64: str | None = encode_rgb_to_base64_png(win_rgb_resized)
        winning_gradcam_b64: str | None = cam_result.overlay_base64
    else:
        status = "no_clear_defect"
        pred_class = None
        confidence = candidates[0][1].confidence if candidates else 0.0
        winning_bbox = None
        winning_crop_b64 = None
        winning_gradcam_b64 = None

    annotated_rgb = _draw_annotated_image(image_bgr, tiles, winning_tile)
    annotated_b64 = encode_rgb_to_base64_png(annotated_rgb)

    tiles_payload = [
        {
            "row": t.row,
            "col": t.col,
            "bbox": list(t.bbox),
            "predicted_class": t.predicted_class,
            "confidence": t.confidence,
            "is_background": t.is_background,
        }
        for t in tiles
    ]

    return ScanResult(
        status=status,
        predicted_class=pred_class,
        confidence=round(confidence, 4),
        winning_bbox=winning_bbox,
        tiles=tiles_payload,
        warnings=warnings,
        annotated_full_image_base64=annotated_b64,
        winning_crop_base64=winning_crop_b64,
        winning_gradcam_base64=winning_gradcam_b64,
    )
