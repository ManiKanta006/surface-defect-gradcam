"""FastAPI backend serving surface defect classification and Grad-CAM heatmaps."""

from __future__ import annotations

import io
import time
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.config import confidence_band, load_config, select_device
from src.dataset import build_transforms
from src.gradcam import GradCAM, encode_rgb_to_base64_png
from src.model import load_model
from src.preprocess import preprocess_surface_image
from src.scanner import scan_image_patches


class ClassProbability(BaseModel):
    label: str
    probability: float


class GradCAMStats(BaseModel):
    peak_x: int
    peak_y: int
    activated_area_pct: float
    overlay_alpha: float
    target_class: str


class HealthResponse(BaseModel):
    status: str
    device: str
    model_name: str
    checkpoint_loaded: bool
    checkpoint_path: str
    num_classes: int
    classes: list[str]


class PredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    confidence_band: str
    top_3: list[ClassProbability]
    latency_ms: float
    checkpoint_loaded: bool
    model_name: str
    device: str
    warnings: list[str]
    applied_steps: list[str]
    gradcam_stats: GradCAMStats
    processed_image_base64: str
    gradcam_overlay_base64: str
    side_by_side_base64: str


class TileMetadata(BaseModel):
    row: int
    col: int
    bbox: list[int]
    predicted_class: str
    confidence: float
    is_background: bool


class ScanResponse(BaseModel):
    status: str
    predicted_class: str | None
    confidence: float
    winning_bbox: list[int] | None
    tiles: list[TileMetadata]
    warnings: list[str]
    latency_ms: float
    grid_size: int
    overlap: float
    min_confidence: float
    checkpoint_loaded: bool
    model_name: str
    device: str
    annotated_full_image_base64: str
    winning_crop_base64: str | None
    winning_gradcam_base64: str | None


class InferenceEngine:
    """Lazy-initialized model + transform + Grad-CAM runner."""

    def __init__(self) -> None:
        self.cfg = load_config()
        self.device = select_device(self.cfg.model.device)
        self.model, self.class_names, self.checkpoint_loaded = load_model(
            checkpoint_path=self.cfg.paths.checkpoint_path,
            model_name=self.cfg.model.model_name,
            class_names=self.cfg.model.class_names,
            pretrained=self.cfg.model.pretrained,
            dropout=self.cfg.model.dropout,
            device=self.device,
        )
        _, self.eval_transform = build_transforms(image_size=self.cfg.model.image_size)

    def predict(
        self,
        image_bytes: bytes,
        alpha: float | None = None,
        auto_crop: bool = True,
        to_grayscale: bool = True,
        normalize_lighting: bool = True,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                pil_raw = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported image file. Upload a valid PNG, JPG, or WebP.",
            ) from exc

        t0 = time.perf_counter()

        raw_bgr = cv2.cvtColor(np.array(pil_raw, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        prep = preprocess_surface_image(
            raw_bgr,
            auto_crop=auto_crop,
            to_grayscale=to_grayscale,
            normalize_lighting=normalize_lighting,
        )
        pil_img = Image.fromarray(prep.image_rgb, mode="RGB")

        overlay_alpha = (
            float(np.clip(alpha, 0.0, 1.0))
            if alpha is not None
            else self.cfg.thresholds.default_overlay_alpha
        )

        # Keep display image aligned with model input resolution for crisp overlay coords
        size = self.cfg.model.image_size
        resized_rgb = np.array(pil_img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)
        input_tensor = self.eval_transform(pil_img).unsqueeze(0).to(self.device)

        with GradCAM(self.model, self.model.target_layer) as cam:
            cam_result, logits = cam.generate(
                input_tensor=input_tensor,
                original_rgb=resized_rgb,
                alpha=overlay_alpha,
                activation_threshold=self.cfg.thresholds.activation_threshold,
            )

        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        k = min(3, len(self.class_names))
        top_indices = np.argsort(probs)[::-1][:k]

        top_3 = [
            {
                "label": self.class_names[int(idx)],
                "probability": round(float(probs[int(idx)]), 4),
            }
            for idx in top_indices
        ]
        pred_idx = int(top_indices[0])
        pred_prob = float(probs[pred_idx])
        processed_b64 = encode_rgb_to_base64_png(resized_rgb)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(pred_prob, 4),
            "confidence_band": confidence_band(pred_prob, self.cfg.thresholds),
            "top_3": top_3,
            "latency_ms": round(latency_ms, 2),
            "checkpoint_loaded": self.checkpoint_loaded,
            "model_name": self.model.model_name,
            "device": str(self.device),
            "warnings": prep.warnings,
            "applied_steps": prep.applied_steps,
            "gradcam_stats": {
                "peak_x": cam_result.peak_x,
                "peak_y": cam_result.peak_y,
                "activated_area_pct": cam_result.activated_area_pct,
                "overlay_alpha": round(overlay_alpha, 2),
                "target_class": self.class_names[cam_result.target_class],
            },
            "processed_image_base64": processed_b64,
            "gradcam_overlay_base64": cam_result.overlay_base64,
            "side_by_side_base64": cam_result.side_by_side_base64,
        }

    def scan(
        self,
        image_bytes: bytes,
        grid_size: int = 3,
        overlap: float = 0.2,
        to_grayscale: bool = True,
        normalize_lighting: bool = True,
        min_confidence: float = 0.60,
        alpha: float | None = None,
    ) -> dict[str, Any]:
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if not (2 <= grid_size <= 8):
            raise HTTPException(
                status_code=400,
                detail="grid_size must be between 2 and 8.",
            )

        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                pil_raw = img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported image file. Upload a valid PNG, JPG, or WebP.",
            ) from exc

        t0 = time.perf_counter()
        raw_bgr = cv2.cvtColor(np.array(pil_raw, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        overlay_alpha = (
            float(np.clip(alpha, 0.0, 1.0))
            if alpha is not None
            else self.cfg.thresholds.default_overlay_alpha
        )

        with GradCAM(self.model, self.model.target_layer) as cam:
            res = scan_image_patches(
                image_bgr=raw_bgr,
                model=self.model,
                gradcam=cam,
                preprocess_fn=preprocess_surface_image,
                class_names=self.class_names,
                eval_transform=self.eval_transform,
                device=self.device,
                grid_size=grid_size,
                overlap=overlap,
                min_confidence=min_confidence,
                to_grayscale=to_grayscale,
                normalize_lighting=normalize_lighting,
                image_size=self.cfg.model.image_size,
                overlay_alpha=overlay_alpha,
                activation_threshold=self.cfg.thresholds.activation_threshold,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": res.status,
            "predicted_class": res.predicted_class,
            "confidence": res.confidence,
            "winning_bbox": list(res.winning_bbox) if res.winning_bbox is not None else None,
            "tiles": res.tiles,
            "warnings": res.warnings,
            "latency_ms": round(latency_ms, 2),
            "grid_size": grid_size,
            "overlap": round(overlap, 2),
            "min_confidence": round(min_confidence, 2),
            "checkpoint_loaded": self.checkpoint_loaded,
            "model_name": self.model.model_name,
            "device": str(self.device),
            "annotated_full_image_base64": res.annotated_full_image_base64,
            "winning_crop_base64": res.winning_crop_base64,
            "winning_gradcam_base64": res.winning_gradcam_base64,
        }


def create_app(engine: InferenceEngine | None = None) -> FastAPI:
    app = FastAPI(
        title="surface-defect-gradcam",
        description="Surface Defect Detection & Grad-CAM Interpretability API",
        version="1.0.0",
    )
    app.state.engine = engine

    def get_engine() -> InferenceEngine:
        if app.state.engine is None:
            app.state.engine = InferenceEngine()
        return app.state.engine

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        eng = get_engine()
        return HealthResponse(
            status="ok",
            device=str(eng.device),
            model_name=eng.model.model_name,
            checkpoint_loaded=eng.checkpoint_loaded,
            checkpoint_path=str(eng.cfg.paths.checkpoint_path),
            num_classes=len(eng.class_names),
            classes=eng.class_names,
        )

    @app.post("/predict", response_model=PredictResponse)
    async def predict(
        file: UploadFile = File(...),
        alpha: float | None = Form(default=None),
        auto_crop: bool = Form(default=True),
        to_grayscale: bool = Form(default=True),
        normalize_lighting: bool = Form(default=True),
    ) -> PredictResponse:
        eng = get_engine()
        data = await file.read()
        result = eng.predict(
            data,
            alpha=alpha,
            auto_crop=auto_crop,
            to_grayscale=to_grayscale,
            normalize_lighting=normalize_lighting,
        )
        return PredictResponse(**result)

    @app.post("/scan", response_model=ScanResponse)
    async def scan(
        file: UploadFile = File(...),
        grid_size: int = Form(default=3),
        overlap: float = Form(default=0.2),
        to_grayscale: bool = Form(default=True),
        normalize_lighting: bool = Form(default=True),
        min_confidence: float = Form(default=0.60),
        alpha: float | None = Form(default=None),
    ) -> ScanResponse:
        eng = get_engine()
        data = await file.read()
        result = eng.scan(
            data,
            grid_size=grid_size,
            overlap=overlap,
            to_grayscale=to_grayscale,
            normalize_lighting=normalize_lighting,
            min_confidence=min_confidence,
            alpha=alpha,
        )
        return ScanResponse(**result)

    frontend_dir = load_config().paths.frontend_dir
    if frontend_dir.is_dir():
        @app.get("/", include_in_schema=False)
        def serve_index() -> FileResponse:
            return FileResponse(frontend_dir / "index.html")

        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()
