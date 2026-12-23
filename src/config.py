"""Central configuration for paths, model settings, classes, and thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# NEU Surface Defect Database canonical 6 classes
NEU_CLASSES: tuple[str, ...] = (
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def select_device(preferred: str = "auto") -> torch.device:
    """Resolve torch device, preferring CUDA when available."""
    choice = (preferred or "auto").strip().lower()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(choice)


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem paths relative to project root."""

    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data" / "neu"
    checkpoints_dir: Path = PROJECT_ROOT / "checkpoints"
    checkpoint_path: Path = PROJECT_ROOT / "checkpoints" / "best_defect_model.pt"
    reports_dir: Path = PROJECT_ROOT / "reports"
    confusion_matrix_path: Path = PROJECT_ROOT / "reports" / "confusion_matrix.png"
    gradcam_grid_path: Path = PROJECT_ROOT / "reports" / "gradcam_samples.png"
    frontend_dir: Path = PROJECT_ROOT / "frontend"


@dataclass(frozen=True)
class ModelConfig:
    """Backbone and preprocessing settings."""

    model_name: str = "resnet18"  # supported: "resnet18", "mobilenet_v3_small"
    image_size: int = 224
    pretrained: bool = True
    dropout: float = 0.2
    class_names: tuple[str, ...] = NEU_CLASSES
    device: str = "auto"

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass(frozen=True)
class ThresholdConfig:
    """Confidence bands and Grad-CAM activation threshold."""

    high_confidence: float = 0.80
    medium_confidence: float = 0.55
    activation_threshold: float = 0.50  # heatmap [0, 1] cutoff for activated area %
    default_overlay_alpha: float = 0.45


@dataclass(frozen=True)
class TrainConfig:
    """Default training hyperparameters tuned for RTX 3050 (6 GB VRAM)."""

    epochs: int = 12
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-2
    num_workers: int = 2
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_config() -> AppConfig:
    """Load configuration with optional environment variable overrides."""
    checkpoint_override = os.getenv("SDG_CHECKPOINT_PATH")
    data_override = os.getenv("SDG_DATA_DIR")

    paths = PathsConfig(
        data_dir=Path(data_override) if data_override else PROJECT_ROOT / "data" / "neu",
        checkpoint_path=(
            Path(checkpoint_override)
            if checkpoint_override
            else PROJECT_ROOT / "checkpoints" / "best_defect_model.pt"
        ),
    )
    model = ModelConfig(
        model_name=os.getenv("SDG_MODEL_NAME", "resnet18").strip().lower(),
        image_size=_env_int("SDG_IMAGE_SIZE", 224),
        pretrained=_env_bool("SDG_PRETRAINED", True),
        dropout=_env_float("SDG_DROPOUT", 0.2),
        device=os.getenv("SDG_DEVICE", "auto"),
    )
    thresholds = ThresholdConfig(
        high_confidence=_env_float("SDG_HIGH_CONF", 0.80),
        medium_confidence=_env_float("SDG_MED_CONF", 0.55),
        activation_threshold=_env_float("SDG_ACTIVATION_THRESHOLD", 0.50),
        default_overlay_alpha=_env_float("SDG_OVERLAY_ALPHA", 0.45),
    )
    train = TrainConfig(
        epochs=_env_int("SDG_EPOCHS", 12),
        batch_size=_env_int("SDG_BATCH_SIZE", 32),
        lr=_env_float("SDG_LR", 3e-4),
        weight_decay=_env_float("SDG_WEIGHT_DECAY", 1e-2),
        num_workers=_env_int("SDG_NUM_WORKERS", 2),
        seed=_env_int("SDG_SEED", 42),
    )
    return AppConfig(paths=paths, model=model, thresholds=thresholds, train=train)


def confidence_band(probability: float, thresholds: ThresholdConfig | None = None) -> str:
    """Classify top-1 softmax probability into a human-readable band."""
    t = thresholds or ThresholdConfig()
    if probability >= t.high_confidence:
        return "HIGH"
    if probability >= t.medium_confidence:
        return "MEDIUM"
    return "LOW"


DEFAULT_CONFIG = AppConfig()
