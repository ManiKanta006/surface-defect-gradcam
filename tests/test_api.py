"""API integration tests for /health and /predict endpoints."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import InferenceEngine, create_app
from src.config import NEU_CLASSES


def _make_png_bytes(size: int = 224) -> bytes:
    arr = np.random.randint(60, 200, size=(size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("SDG_PRETRAINED", "false")
    monkeypatch.setenv("SDG_DEVICE", "cpu")
    monkeypatch.setenv("SDG_CHECKPOINT_PATH", "/tmp/nonexistent_sdg_ckpt.pt")
    engine = InferenceEngine()
    app = create_app(engine=engine)
    return TestClient(app)


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "resnet18"
    assert body["checkpoint_loaded"] is False
    assert body["num_classes"] == len(NEU_CLASSES)
    assert body["classes"] == list(NEU_CLASSES)


def test_predict_endpoint_valid_image(client: TestClient) -> None:
    png_bytes = _make_png_bytes(224)
    res = client.post(
        "/predict",
        files={"file": ("sample.png", png_bytes, "image/png")},
        data={"alpha": "0.5"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_class"] in NEU_CLASSES
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["confidence_band"] in {"HIGH", "MEDIUM", "LOW"}
    assert len(body["top_3"]) == 3
    assert body["latency_ms"] >= 0.0
    assert isinstance(body["warnings"], list)
    assert isinstance(body["applied_steps"], list)
    assert "clahe_lighting" in body["applied_steps"]
    assert "grayscale_align" in body["applied_steps"]
    assert 0.0 <= body["gradcam_stats"]["activated_area_pct"] <= 100.0
    assert len(base64.b64decode(body["processed_image_base64"])) > 100
    assert len(base64.b64decode(body["gradcam_overlay_base64"])) > 100
    assert len(base64.b64decode(body["side_by_side_base64"])) > 100


def test_predict_can_disable_autoprep(client: TestClient) -> None:
    png_bytes = _make_png_bytes(224)
    res = client.post(
        "/predict",
        files={"file": ("raw.png", png_bytes, "image/png")},
        data={
            "auto_crop": "false",
            "to_grayscale": "false",
            "normalize_lighting": "false",
        },
    )
    assert res.status_code == 200
    assert res.json()["applied_steps"] == []


def test_predict_rejects_invalid_upload(client: TestClient) -> None:
    res = client.post(
        "/predict",
        files={"file": ("not_an_image.txt", b"hello world", "text/plain")},
    )
    assert res.status_code == 400
    assert "Invalid or unsupported image file" in res.json()["detail"]


def test_predict_rejects_empty_upload(client: TestClient) -> None:
    res = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert res.status_code == 400
    assert "empty" in res.json()["detail"].lower()


def test_scan_endpoint_valid_image(client: TestClient) -> None:
    png_bytes = _make_png_bytes(320)
    res = client.post(
        "/scan",
        files={"file": ("full_photo.png", png_bytes, "image/png")},
        data={"grid_size": "2", "overlap": "0.2", "min_confidence": "0.0"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "defect_detected"
    assert body["grid_size"] == 2
    assert len(body["tiles"]) == 4
    assert body["latency_ms"] >= 0.0
    assert body["winning_bbox"] is not None
    assert len(base64.b64decode(body["annotated_full_image_base64"])) > 100
    assert len(base64.b64decode(body["winning_crop_base64"])) > 100
    assert len(base64.b64decode(body["winning_gradcam_base64"])) > 100


def test_scan_rejects_invalid_upload_and_grid(client: TestClient) -> None:
    bad_file = client.post(
        "/scan",
        files={"file": ("bad.txt", b"not an image", "text/plain")},
    )
    assert bad_file.status_code == 400

    bad_grid = client.post(
        "/scan",
        files={"file": ("ok.png", _make_png_bytes(224), "image/png")},
        data={"grid_size": "9"},
    )
    assert bad_grid.status_code == 400
    assert "grid_size" in bad_grid.json()["detail"]
