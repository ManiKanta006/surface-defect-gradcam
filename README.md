# surface-defect-gradcam

Surface Defect Detection, Anomaly Classification, and Model Interpretability (**Grad-CAM**) built with PyTorch, OpenCV, FastAPI, and a dark-slate single-page inspection console.

> **Portfolio Project 2 (ML Intern — Entrupy):** Demonstrates end-to-end visual inspection, GPU-accelerated fine-tuning, and gradient-based visual interpretability showing *where* a model looks before trusting its classification verdict.

---

## Architecture

```
Upload / ImageFolder Patch
        │
        ▼
  Preprocessing (Resize 224×224, ImageNet Normalize)
        │
        ▼
  DefectClassifier (ResNet-18 or MobileNetV3-Small)
        │
   ┌────┴──────────────────────┐
   ▼                           ▼
Softmax Top-3            Grad-CAM Hooks
& Confidence Band        (Final Conv Layer)
                               │
                               ▼
                         Normalized [0, 1] Heatmap
                         + OpenCV COLORMAP_JET Overlay
                         + Peak (x, y) & Activated Area %
        │
        ▼
  FastAPI (/health, /predict) ──► Dark-Slate Web UI
```

## How Grad-CAM Works

Instead of relying on an opaque softmax label, `src/gradcam.py` implements **Grad-CAM** from scratch using PyTorch forward and backward hooks on the final convolutional block (`layer4[-1]` for `resnet18`, `features[-1]` for `mobilenet_v3_small`):

1. Run a forward pass and save the spatial feature maps $A^k$.
2. Backpropagate the target class logit $y^c$ to obtain gradients $\frac{\partial y^c}{\partial A^k}$.
3. Global-average-pool the gradients over height and width to compute channel weights $\alpha_k^c$.
4. Form the weighted sum, apply $\text{ReLU}\left(\sum_k \alpha_k^c A^k\right)$, upsample bilinearly to `224×224`, and normalize to `[0, 1]`.
5. Blend with `cv2.COLORMAP_JET` and report peak activation coordinates and activated area percentage (`heatmap >= 0.50`).

## Project Structure

```
surface-defect-gradcam/
├── src/
│   ├── config.py     # Paths, model settings, NEU classes, thresholds, device selection
│   ├── dataset.py    # ImageFolder loader, stratified splits, synthetic demo generator
│   ├── model.py      # ResNet-18 / MobileNetV3-Small classifier + checkpoint helpers
│   ├── gradcam.py    # From-scratch PyTorch Grad-CAM + OpenCV overlay + base64 PNG encoder
│   ├── train.py      # AMP training loop (AdamW, cosine LR, metrics, plots)
│   └── api.py        # FastAPI backend (/health, /predict + static frontend serving)
├── frontend/         # Dark-slate single-page inspection UI
├── tests/            # pytest suite (model, Grad-CAM, API)
└── requirements.txt
```

## Quickstart

Activate your Python/GPU environment (`/home/manikanta/tf-gpu`), then run:

### 1. Prepare Dataset

Print NEU Surface Defect Database download instructions:
```bash
/home/manikanta/tf-gpu/bin/python -m src.dataset
```

Or generate a synthetic demo dataset immediately (6 classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`):
```bash
/home/manikanta/tf-gpu/bin/python -m src.dataset --synthetic-demo --output-dir data/synthetic_neu --samples-per-class 60
```

### 2. Train the Model (AMP on RTX 3050)

```bash
/home/manikanta/tf-gpu/bin/python -m src.train --data-dir data/synthetic_neu --synthetic-demo --epochs 12 --batch-size 32 --model-name resnet18
```

This saves:
- `checkpoints/best_defect_model.pt`
- `reports/confusion_matrix.png`
- `reports/gradcam_samples.png`

### 3. Run the API & Web Console

```bash
/home/manikanta/tf-gpu/bin/uvicorn src.api:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

### 4. Run Tests

```bash
/home/manikanta/tf-gpu/bin/pytest -v
```

## Benchmarks

Trained on the **NEU Surface Defect Database** (1,800 images, 300/class, stratified 70/15/15 split) on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** with mixed precision (`torch.amp.autocast("cuda")`).

| Dataset | Backbone | Epochs | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Median Latency (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NEU Surface Defect | `resnet18` | 12 | **100.0%** | **1.0000** | **99.63%** | **0.9963** | **16.52** |
| NEU Surface Defect | `mobilenet_v3_small` | — | — | — | — | — | — |

*Latency includes preprocessing, forward/backward Grad-CAM attribution, OpenCV `COLORMAP_JET` overlay, and base64 PNG encoding.*

## Why Visual Interpretability Matters in Authentication (Entrupy Relevance)

In high-stakes physical authentication (luxury goods, electronics, industrial QA), a bare predicted label is insufficient:

- **Catching Shortcut Learning:** Grad-CAM immediately exposes if a classifier latches onto background lighting, dust, or framing borders instead of actual surface anomalies (scratches, crazing, pitting).
- **Human-in-the-Loop Escalation:** Pairing softmax confidence bands (`HIGH` / `MEDIUM` / `LOW`) with localized activation heatmaps lets analysts verify borderline cases rapidly.
- **Auditability & Trust:** Storing the side-by-side overlay and activated-area statistics provides a traceable visual rationale for every automated decision.
