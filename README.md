# surface-defect-gradcam

Surface defect classification with from-scratch PyTorch Grad-CAM visual interpretability, automatic phone-photo preprocessing, and overlapping patch-grid full-photo scanning.

## Key Features

- **Defect Classifier (`src/model.py`, `src/train.py`)**: `resnet18` (default) with `mobilenet_v3_small` option trained on the 6-class NEU Surface Defect Database (`crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`). Saves the best checkpoint to `checkpoints/best_defect_model.pt` and falls back gracefully when no checkpoint is present.
- **From-Scratch Grad-CAM (`src/gradcam.py`)**: Uses PyTorch forward and backward hooks on the final convolutional block (`layer4[-1]` for `resnet18`, `features[-1]` for `mobilenet_v3_small`) to produce a normalized `[0, 1]` heatmap, peak `(x, y)` coordinates, activated area percentage (`>= 0.50`), and an OpenCV `COLORMAP_JET` overlay encoded as base64 PNG.
- **Automatic Photo Preprocessing (`src/preprocess.py`)**: Prepares raw color photos for the grayscale NEU domain via optional square center-cropping, CLAHE luminance normalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`), grayscale-to-3-channel alignment, and non-blocking blur (Laplacian variance) and glare (`pixel >= 250`) warning checks.
- **Full-Photo Sliding-Window Scan (`src/scanner.py`)**: Slices full photos into overlapping square tiles (`2×2` up to `8×8` configurable grid, default `3×3` with `0.2` overlap), skips flat/low-texture background tiles using pixel standard deviation and Canny edge density, runs a single batched forward pass across all tiles, annotates the winning bounding box on the full image, and executes Grad-CAM only on the winning tile.
- **FastAPI Backend & Inspection UI (`src/api.py`, `frontend/`)**: Provides `GET /health`, `POST /predict`, and `POST /scan`, served alongside a single-page dark-slate interface featuring a Single Patch vs. Full Photo Scan switcher, grid-size selector (`2×2`, `3×3`, `4×4`, `5×5`, `6×6`, `8×8`), interactive clickable tile selection, live Grad-CAM opacity slider, top-3 probability bars, non-blocking warning pills, and session history.

## Architecture & Project Structure

```mermaid
flowchart LR
    A["Uploaded Image"] --> B{"Mode"}
    B -- "/predict" --> C["Auto-Preprocess<br/>(crop, CLAHE, grayscale)"]
    B -- "/scan" --> D["Overlapping Tile Grid<br/>(2×2 to 8×8, bg filter)"]
    C --> E["DefectClassifier<br/>(ResNet-18 / MobileNetV3-Small)"]
    D --> E
    E --> F["Softmax Probabilities &<br/>Confidence Band"]
    E --> G["Grad-CAM Hooks<br/>(normalized [0, 1] heatmap)"]
    G --> H["COLORMAP_JET Overlay +<br/>Peak (x, y) & Area %"]
```

```text
surface-defect-gradcam/
├── src/
│   ├── __init__.py
│   ├── config.py       # Paths, NEU classes, thresholds, device selection
│   ├── dataset.py      # ImageFolder loader, stratified splits, synthetic demo generator
│   ├── model.py        # ResNet-18 / MobileNetV3-Small classifier & checkpoint helpers
│   ├── gradcam.py      # From-scratch PyTorch Grad-CAM & OpenCV overlay
│   ├── preprocess.py   # Center-crop, CLAHE, grayscale alignment, glare/blur warnings
│   ├── scanner.py      # Batched sliding-window tile scanner with bg filtering
│   ├── train.py        # Mixed-precision training loop, confusion matrix & Grad-CAM grid
│   └── api.py          # FastAPI backend (/health, /predict, /scan)
├── frontend/
│   ├── index.html      # Single-page inspection UI
│   ├── styles.css
│   └── app.js          # Mode switcher, interactive tile selection, live opacity blend
├── reports/
│   ├── confusion_matrix.png
│   └── gradcam_samples.png
├── tests/
│   ├── test_model.py
│   ├── test_gradcam.py
│   ├── test_preprocess.py
│   ├── test_scanner.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

## Quickstart

Requirements: Python 3.10+. A CUDA-capable GPU is recommended for training and low-latency inference; CPU fallback is supported automatically.

```bash
git clone https://github.com/ManiKanta006/surface-defect-gradcam.git
cd surface-defect-gradcam

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Run Tests

```bash
pytest -v
```

### Prepare Dataset & Train

Print dataset download instructions for the NEU Surface Defect Database:

```bash
python -m src.dataset
```

Or generate a synthetic 6-class demo dataset to run the training pipeline immediately:

```bash
python -m src.dataset --synthetic-demo --output-dir data/synthetic_neu --samples-per-class 60
```

Train with mixed precision (`AdamW`, cosine LR schedule, data augmentation):

```bash
python -m src.train --data-dir data/neu --model-name resnet18 --epochs 12 --batch-size 32
```

Training saves:
- `checkpoints/best_defect_model.pt`
- `reports/confusion_matrix.png`
- `reports/gradcam_samples.png`

### Start the API & UI

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://127.0.0.1:8000` for the web console or `http://127.0.0.1:8000/docs` for interactive OpenAPI documentation.

### API Endpoints

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/health` | `GET` | Service status, active device, model name, checkpoint status, class list |
| `/predict` | `POST` | Single-patch classification + Grad-CAM (`alpha`, `auto_crop`, `to_grayscale`, `normalize_lighting`) |
| `/scan` | `POST` | Full-photo patch-grid scan (`grid_size` 2–8, `overlap`, `to_grayscale`, `normalize_lighting`, `min_confidence`, `alpha`) |

## Benchmarks & Reports

Evaluated on the NEU Surface Defect Database (1,800 images, 300 per class, stratified 70/15/15 split: 1,260 train / 270 validation / 270 test):

| Backbone | Epochs | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Test Loss | Median Latency (ms, GPU) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | 12 | `100.0%` | `1.0000` | `99.63%` | `0.9963` | `0.0111` | `16.52` |

*Latency includes preprocessing, forward/backward Grad-CAM pass, OpenCV `COLORMAP_JET` overlay, and base64 PNG encoding.*

Generated visual reports:
- Validation confusion matrix: [reports/confusion_matrix.png](reports/confusion_matrix.png)
- Sample Grad-CAM localization grid: [reports/gradcam_samples.png](reports/gradcam_samples.png)

## Known Limitations & Out-of-Distribution Behavior

- **No Normal / Clean Class**: The NEU dataset contains only 6 defect categories and no `"normal"` / `"clean"` class. Every non-background input is forced to map to one of the 6 defect labels.
- **Grayscale Steel Domain**: The classifier is trained exclusively on grayscale hot-rolled steel surface close-ups. On non-metal surfaces or everyday objects, convolutional filters still react to edges, seams, creases, and rough textures (for example, straight vertical edges activating `scratches`, or rough/cracked regions activating `crazing`). Grad-CAM exposes these activations directly so users can verify whether the prediction targets a real anomaly or a structural edge.
- **Future Improvements**:
  - Add a `"normal / clean"` class and calibrated out-of-distribution rejection.
  - Place a Stage-1 object detector or segmentation model (e.g., YOLO / RT-DETR) before defect classification to isolate the target part from surrounding background.
  - Expand training to multi-material industrial anomaly datasets (e.g., MVTec AD).

## Testing & Verification

The test suite covers model forward passes, checkpoint roundtrip and fallback, Grad-CAM output shapes and `[0, 1]` bounds, phone-photo preprocessing (cropping, grayscale alignment, CLAHE, glare warning), patch-grid scanning (tile bounds, flat background filtering, Grad-CAM output), and FastAPI endpoint validation (`/health`, `/predict`, `/scan`).

Latest run (`pytest -v`): **21 passed** (zero warnings).
