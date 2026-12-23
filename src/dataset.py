"""Dataset loading, stratified splits, and synthetic NEU-style demo generator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD, NEU_CLASSES

DOWNLOAD_INSTRUCTIONS = """
NEU Surface Defect Database is not bundled automatically (requires Kaggle/manual download).

Option 1 — Download via Kaggle CLI:
    kaggle datasets download -d kaustubhdikshit/neu-surface-defect-database -p data/raw --unzip
    # Then arrange into ImageFolder layout: data/neu/<class_name>/*.jpg

Option 2 — Use any custom ImageFolder directory:
    python -m src.train --data-dir /path/to/your_dataset

Option 3 — Generate a realistic synthetic demo dataset immediately:
    python -m src.dataset --synthetic-demo --output-dir data/synthetic_neu --samples-per-class 60
""".strip()


def build_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Build train (augmented) and eval (deterministic) torchvision transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.18, contrast=0.18),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def _make_metal_texture(size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a realistic brushed/rolled grayscale steel background patch."""
    base = rng.normal(loc=132.0, scale=14.0, size=(size, size)).astype(np.float32)
    # Subtle horizontal rolling streaks
    streak = rng.normal(loc=0.0, scale=9.0, size=(size, 1)).astype(np.float32)
    streak = cv2.GaussianBlur(streak, (1, 11), 0)
    base += streak
    # Low-frequency lighting gradient
    gx = np.linspace(-10.0, 10.0, size, dtype=np.float32)[None, :]
    gy = np.linspace(-8.0, 8.0, size, dtype=np.float32)[:, None]
    angle = rng.uniform(0, 2 * np.pi)
    base += gx * np.cos(angle) + gy * np.sin(angle)
    base = cv2.GaussianBlur(base, (3, 3), 0)
    return np.clip(base, 0, 255).astype(np.uint8)


def _draw_defect(img: np.ndarray, class_name: str, rng: np.random.Generator) -> np.ndarray:
    """Overlay a class-specific synthetic defect signature onto a metal patch."""
    h, w = img.shape
    out = img.copy()

    if class_name == "crazing":
        # Fine interconnected crack network
        for _ in range(rng.integers(14, 24)):
            pts = []
            x, y = int(rng.integers(10, w - 10)), int(rng.integers(10, h - 10))
            pts.append((x, y))
            for _ in range(rng.integers(4, 8)):
                x = int(np.clip(x + rng.integers(-28, 29), 0, w - 1))
                y = int(np.clip(y + rng.integers(-28, 29), 0, h - 1))
                pts.append((x, y))
            color = int(rng.integers(35, 78))
            cv2.polylines(out, [np.array(pts, dtype=np.int32)], False, color, 1, cv2.LINE_AA)

    elif class_name == "inclusion":
        # Dark elongated embedded slag/impurity streaks
        for _ in range(rng.integers(2, 6)):
            x = int(rng.integers(20, w - 20))
            y = int(rng.integers(20, h - 20))
            axes = (int(rng.integers(3, 9)), int(rng.integers(16, 42)))
            angle = float(rng.uniform(-20, 20))
            color = int(rng.integers(15, 55))
            cv2.ellipse(out, (x, y), axes, angle, 0, 360, color, -1)
        out = cv2.GaussianBlur(out, (3, 3), 0)

    elif class_name == "patches":
        # Large irregular mottled bright/dark oxidation patches
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(rng.integers(4, 9)):
            cx = int(rng.integers(20, w - 20))
            cy = int(rng.integers(20, h - 20))
            rx = int(rng.integers(18, 46))
            ry = int(rng.integers(18, 46))
            val = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 75.0))
            layer = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(layer, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, val, -1)
            mask += cv2.GaussianBlur(layer, (21, 21), 0)
        out = np.clip(out.astype(np.float32) + mask, 0, 255).astype(np.uint8)

    elif class_name == "pitted_surface":
        # Scattered dark circular corrosion pits
        for _ in range(rng.integers(35, 75)):
            cx = int(rng.integers(5, w - 5))
            cy = int(rng.integers(5, h - 5))
            r = int(rng.integers(1, 5))
            color = int(rng.integers(20, 68))
            cv2.circle(out, (cx, cy), r, color, -1)
            if r >= 3:
                cv2.circle(out, (cx - 1, cy - 1), 1, int(rng.integers(165, 210)), -1)

    elif class_name == "rolled-in_scale":
        # Dark scaly clusters aligned roughly along rolling direction
        for _ in range(rng.integers(5, 10)):
            cx = int(rng.integers(18, w - 18))
            cy = int(rng.integers(18, h - 18))
            for _ in range(rng.integers(6, 14)):
                ox = int(np.clip(cx + rng.integers(-22, 23), 2, w - 3))
                oy = int(np.clip(cy + rng.integers(-10, 11), 2, h - 3))
                r = int(rng.integers(2, 6))
                color = int(rng.integers(25, 75))
                cv2.circle(out, (ox, oy), r, color, -1)
        out = cv2.GaussianBlur(out, (3, 3), 0)

    elif class_name == "scratches":
        # High-contrast linear abrasion scratches
        for _ in range(rng.integers(2, 6)):
            vertical = bool(rng.random() < 0.65)
            if vertical:
                x1 = int(rng.integers(20, w - 20))
                x2 = int(np.clip(x1 + rng.integers(-14, 15), 5, w - 6))
                y1, y2 = int(rng.integers(0, 35)), int(rng.integers(h - 35, h))
            else:
                y1 = int(rng.integers(20, h - 20))
                y2 = int(np.clip(y1 + rng.integers(-14, 15), 5, h - 6))
                x1, x2 = int(rng.integers(0, 35)), int(rng.integers(w - 35, w))
            thickness = int(rng.integers(1, 3))
            color = int(rng.choice([rng.integers(210, 250), rng.integers(15, 45)]))
            cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    return out


def generate_synthetic_dataset(
    output_dir: Path | str,
    samples_per_class: int = 40,
    image_size: int = 200,
    classes: Sequence[str] = NEU_CLASSES,
    seed: int = 42,
) -> Path:
    """Generate a synthetic ImageFolder dataset mimicking NEU surface defect textures."""
    out_root = Path(output_dir)
    rng = np.random.default_rng(seed)

    for class_name in classes:
        class_dir = out_root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            base = _make_metal_texture(image_size, rng)
            patch = _draw_defect(base, class_name, rng)
            rgb = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(class_dir / f"{class_name}_{idx:04d}.png"), rgb)

    return out_root


def create_dataloaders(
    data_dir: Path | str,
    image_size: int = 224,
    batch_size: int = 32,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Load an ImageFolder dataset and return stratified train/val/test DataLoaders."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {root}\n\n{DOWNLOAD_INSTRUCTIONS}"
        )

    train_tf, eval_tf = build_transforms(image_size=image_size)
    train_base = datasets.ImageFolder(root=str(root), transform=train_tf)
    eval_base = datasets.ImageFolder(root=str(root), transform=eval_tf)

    if len(train_base) == 0:
        raise ValueError(f"No images found in ImageFolder directory: {root}")

    targets = np.array(train_base.targets)
    indices = np.arange(len(targets))
    holdout_ratio = val_ratio + test_ratio

    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=targets,
    )
    relative_test = test_ratio / holdout_ratio
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=relative_test,
        random_state=seed,
        stratify=targets[holdout_idx],
    )

    pin_memory = False
    train_loader = DataLoader(
        Subset(train_base, train_idx.tolist()),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        Subset(eval_base, val_idx.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        Subset(eval_base, test_idx.tolist()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, list(train_base.classes)


def main() -> None:
    parser = argparse.ArgumentParser(description="NEU Surface Defect dataset helper")
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Generate synthetic textured surface defect images for local testing/demo.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/synthetic_neu",
        help="Output folder for the synthetic dataset.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=60,
        help="Number of synthetic images to generate per defect class.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=200,
        help="Square image size in pixels for synthetic patches.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.synthetic_demo:
        out_path = generate_synthetic_dataset(
            output_dir=args.output_dir,
            samples_per_class=args.samples_per_class,
            image_size=args.image_size,
            seed=args.seed,
        )
        print(
            f"Generated synthetic dataset at {out_path} "
            f"({len(NEU_CLASSES)} classes x {args.samples_per_class} images)."
        )
    else:
        print(DOWNLOAD_INSTRUCTIONS)


if __name__ == "__main__":
    main()
