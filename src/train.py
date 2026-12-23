"""Training script with AMP, AdamW, cosine LR, metrics, confusion matrix & Grad-CAM grid."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.config import IMAGENET_MEAN, IMAGENET_STD, load_config, select_device
from src.dataset import create_dataloaders, generate_synthetic_dataset
from src.gradcam import GradCAM
from src.model import DefectClassifier, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _denormalize_to_rgb_uint8(tensor: torch.Tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    arr = tensor.detach().cpu().numpy() * std + mean
    arr = np.clip(arr.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
    return arr


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    use_amp = device.type == "cuda"
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += float(loss.item()) * images.size(0)
        total_samples += images.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_labels))) if all_labels else 0.0
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, all_labels, all_preds


def save_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#0f1115")
    ax.set_facecolor("#161a22")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title("Validation Confusion Matrix", color="#e6ebf2", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Label", color="#8b95a7")
    ax.set_ylabel("True Label", color="#8b95a7")
    ax.tick_params(colors="#e6ebf2", labelsize=8.5)
    for text in disp.text_.ravel():
        text.set_fontsize(9)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_gradcam_grid(
    model: DefectClassifier,
    val_loader: torch.utils.data.DataLoader,
    class_names: list[str],
    device: torch.device,
    output_path: Path,
    max_samples: int = 6,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    collected: list[tuple[torch.Tensor, int]] = []
    seen_classes: set[int] = set()

    for images, labels in val_loader:
        for img, lbl in zip(images, labels):
            lbl_int = int(lbl.item())
            if lbl_int not in seen_classes:
                collected.append((img, lbl_int))
                seen_classes.add(lbl_int)
            if len(collected) >= max_samples:
                break
        if len(collected) >= max_samples:
            break

    if not collected:
        return

    n = len(collected)
    fig, axes = plt.subplots(n, 2, figsize=(6.2, 2.5 * n), dpi=130)
    fig.patch.set_facecolor("#0f1115")
    if n == 1:
        axes = np.array([axes])

    with GradCAM(model, model.target_layer) as cam:
        for row, (img_tensor, true_idx) in enumerate(collected):
            rgb = _denormalize_to_rgb_uint8(img_tensor)
            result, logits = cam.generate(img_tensor.unsqueeze(0).to(device), rgb)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = result.target_class
            conf = float(probs[pred_idx].item()) * 100.0

            ax_orig, ax_cam = axes[row]
            ax_orig.imshow(rgb)
            ax_orig.set_title(f"True: {class_names[true_idx]}", color="#e6ebf2", fontsize=9)
            ax_orig.axis("off")

            ax_cam.imshow(result.overlay_rgb)
            color = "#10b981" if pred_idx == true_idx else "#ef4444"
            ax_cam.set_title(
                f"Pred: {class_names[pred_idx]} ({conf:.1f}%) | area {result.activated_area_pct:.1f}%",
                color=color,
                fontsize=9,
            )
            ax_cam.axis("off")

    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def train(args: argparse.Namespace) -> dict:
    cfg = load_config()
    set_seed(args.seed)
    device = select_device(args.device)

    data_dir = Path(args.data_dir)
    if args.synthetic_demo and not data_dir.exists():
        print(f"Generating synthetic demo dataset at {data_dir}...")
        generate_synthetic_dataset(
            output_dir=data_dir,
            samples_per_class=args.samples_per_class,
            image_size=cfg.model.image_size,
            seed=args.seed,
        )

    train_loader, val_loader, test_loader, class_names = create_dataloaders(
        data_dir=data_dir,
        image_size=cfg.model.image_size,
        batch_size=args.batch_size,
        val_ratio=cfg.train.val_ratio,
        test_ratio=cfg.train.test_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = DefectClassifier(
        num_classes=len(class_names),
        model_name=args.model_name,
        pretrained=not args.no_pretrained,
        dropout=cfg.model.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = Path(args.checkpoint_path)
    best_f1 = -1.0
    history: list[dict] = []

    print(
        f"Training {args.model_name} on {device} | classes={len(class_names)} "
        f"| epochs={args.epochs} | amp={use_amp}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        correct = 0
        train_preds: list[int] = []
        train_labels: list[int] = []

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * images.size(0)
            total += images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == labels).sum().item())
            train_preds.extend(preds.cpu().tolist())
            train_labels.extend(labels.cpu().tolist())

        scheduler.step()

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        train_f1 = float(f1_score(train_labels, train_preds, average="macro", zero_division=0))

        val_loss, val_acc, val_f1, val_true, val_pred = evaluate(
            model, val_loader, criterion, device
        )

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "train_f1": round(train_f1, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "lr": round(scheduler.get_last_lr()[0], 7),
        }
        history.append(epoch_stats)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss={train_loss:.4f} acc={train_acc:.3f} f1={train_f1:.3f} | "
            f"val loss={val_loss:.4f} acc={val_acc:.3f} f1={val_f1:.3f}"
        )

        if val_f1 >= best_f1:
            best_f1 = val_f1
            save_checkpoint(
                model=model,
                checkpoint_path=ckpt_path,
                class_names=class_names,
                metrics={"val_loss": val_loss, "val_acc": val_acc, "val_f1": val_f1},
                epoch=epoch,
            )

    # Reload best checkpoint for final reports and test evaluation
    best_state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["state_dict"])
    _, val_acc, val_f1, val_true, val_pred = evaluate(model, val_loader, criterion, device)
    test_loss, test_acc, test_f1, _, _ = evaluate(model, test_loader, criterion, device)

    cm_path = Path(args.reports_dir) / "confusion_matrix.png"
    grid_path = Path(args.reports_dir) / "gradcam_samples.png"
    save_confusion_matrix(val_true, val_pred, class_names, cm_path)
    save_gradcam_grid(model, val_loader, class_names, device, grid_path)

    summary = {
        "model_name": args.model_name,
        "device": str(device),
        "checkpoint": str(ckpt_path),
        "best_val_acc": round(val_acc, 4),
        "best_val_f1": round(val_f1, 4),
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 4),
        "test_f1": round(test_f1, 4),
        "confusion_matrix": str(cm_path),
        "gradcam_grid": str(grid_path),
        "history": history,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train surface defect classifier with Grad-CAM reports.")
    parser.add_argument("--data-dir", type=str, default=str(cfg.paths.data_dir))
    parser.add_argument("--synthetic-demo", action="store_true", help="Auto-generate synthetic demo data if missing.")
    parser.add_argument("--samples-per-class", type=int, default=60)
    parser.add_argument("--model-name", type=str, default=cfg.model.model_name, choices=("resnet18", "mobilenet_v3_small"))
    parser.add_argument("--epochs", type=int, default=cfg.train.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.train.batch_size)
    parser.add_argument("--lr", type=float, default=cfg.train.lr)
    parser.add_argument("--num-workers", type=int, default=cfg.train.num_workers)
    parser.add_argument("--device", type=str, default=cfg.model.device)
    parser.add_argument("--checkpoint-path", type=str, default=str(cfg.paths.checkpoint_path))
    parser.add_argument("--reports-dir", type=str, default=str(cfg.paths.reports_dir))
    parser.add_argument("--seed", type=int, default=cfg.train.seed)
    parser.add_argument("--no-pretrained", action="store_true", help="Skip downloading ImageNet weights.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
