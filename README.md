# Vision AI Laboratory

**Deep Learning Image Classification & CNN Analysis Platform**

Vision AI Laboratory is an end-to-end computer vision engineering platform built around a custom **three-Conv2D-layer Convolutional Neural Network** trained from scratch with TensorFlow and Keras 3 to classify **Cat** vs **Dog** images (`128 × 128 × 3` RGB). Every UI module is backed by live FastAPI, TensorFlow, OpenCV, Scikit-learn, SQLite, WebSocket, and ReportLab services.

---

## Project Overview

The platform implements the complete deep learning lifecycle with strict anti-leakage guarantees and reproducible experiment tracking:

1. **Executive Dashboard** — Live dataset counts, partition metrics, CNN parameters (`4,287,809`), latest untouched test-set metrics, experiment history, and backend health.
2. **Dataset Management** — ZIP and local directory ingestion (`Cat/` and `Dog/`), image integrity validation, quarantine tracking, SHA-256 + decoded-pixel deduplication prior to splitting, deterministic `80/10/10` stratified splits (`random_state=42`), paginated gallery, and manifest export.
3. **CNN Architecture Visualizer & Convolution Simulator** — Interactive layer explorer and HTML Canvas `3×3` convolution / ReLU / `2×2` max-pooling simulator backed by exact matrix arithmetic.
4. **Training Control Center** — Non-blocking TensorFlow/Keras training with training-only augmentation, `EarlyStopping`, native `.keras` `ModelCheckpoint`, safe mid-run stopping, and real-time `WebSocket` telemetry with automatic reconnection replay.
5. **Model Performance Center** — Untouched `test`-split evaluation: accuracy, precision, recall, F1-score, specificity, ROC-AUC, confusion matrix, ROC & Precision-Recall curves, classification report, and misclassified image gallery.
6. **Live Image Classification** — Drag-and-drop PNG/JPEG inference using the identical `128 × 128 × 3` `1/255` preprocessing pipeline, probability visualization, latency measurement, and persistent prediction log.
7. **Grad-CAM & Feature Map Explainability** — Genuine Grad-CAM computed from pre-sigmoid class logits ($\pm z$) with respect to `conv2d_3` for both **Cat** and **Dog**, plus real intermediate activation maps from `conv2d_1`, `conv2d_2`, and `conv2d_3`.
8. **Report Center & Mathematical Learning Handbook** — Automated ReportLab PDF, CSV prediction tables, JSON experiment artifacts, and an interactive 19-topic CNN Mathematical Learning Handbook.

---

## Exact CNN Architecture & Mathematics

No pretrained weights or hidden convolutional blocks are used.

| # | Layer | Configuration | Output Shape | Formula | Trainable Params |
|---|---|---|---|---|---|
| 0 | `input_image` | RGB normalized `1/255.0` | `(128, 128, 3)` | $X / 255$ | `0` |
| 1 | `conv2d_1` | 32 filters, `3×3`, stride `1`, `same`, ReLU | `(128, 128, 32)` | $(3\times3\times3 + 1)\times 32$ | `896` |
| 2 | `max_pool_1` | `2×2`, stride `2` | `(64, 64, 32)` | — | `0` |
| 3 | `conv2d_2` | 64 filters, `3×3`, stride `1`, `same`, ReLU | `(64, 64, 64)` | $(3\times3\times32 + 1)\times 64$ | `18,496` |
| 4 | `max_pool_2` | `2×2`, stride `2` | `(32, 32, 64)` | — | `0` |
| 5 | `conv2d_3` | 128 filters, `3×3`, stride `1`, `same`, ReLU | `(32, 32, 128)` | $(3\times3\times64 + 1)\times 128$ | `73,856` |
| 6 | `max_pool_3` | `2×2`, stride `2` | `(16, 16, 128)` | — | `0` |
| 7 | `flatten` | — | `(32768,)` | $16 \times 16 \times 128$ | `0` |
| 8 | `dense_128` | `128` units, ReLU | `(128,)` | $(32,768 + 1)\times 128$ | `4,194,432` |
| 9 | `dropout` | rate `0.5` | `(128,)` | — | `0` |
| 10 | `output_sigmoid` | `1` unit, Sigmoid | `(1,)` | $(128 + 1)\times 1$ | `129` |
| | **Total** | | | | **`4,287,809`** |

- **Loss**: Binary Cross-Entropy $\mathcal{L}(y, p) = -[y \log p + (1-y)\log(1-p)]$
- **Optimizer**: Adam
- **Decision Rule**: $P(\text{Dog} \mid x) \ge 0.5 \Rightarrow \text{Dog}$; $P(\text{Dog} \mid x) < 0.5 \Rightarrow \text{Cat}$
- **Grad-CAM**: Uses pre-sigmoid logit $z = W h + b$ (`+z` for Dog, `-z` for Cat) differentiated with respect to `conv2d_3` feature maps $A^k \in \mathbb{R}^{32\times 32}$:
  $$\alpha_k^c = \frac{1}{32 \times 32} \sum_{i,j} \frac{\partial (\text{score}_c)}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

---

## Technology Stack

- **Backend**: Python 3.11.9, FastAPI, Uvicorn, Pydantic v2, WebSockets, SQLite (`WAL` mode)
- **Deep Learning & CV**: TensorFlow 2.18.0, Keras 3.16.0, NumPy, OpenCV (`opencv-python-headless`), Pillow, Scikit-learn
- **Reporting**: ReportLab (PDF), CSV, JSON
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React, Framer Motion, HTML Canvas

---

## Dataset Requirements

Provide an authentic dataset structured as:

```text
dataset/
  Cat/
    cat_001.jpg
    ...
  Dog/
    dog_001.jpg
    ...
```

- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp` (live classification accepts `.jpg`, `.jpeg`, `.png`).
- Minimum requirement: **at least 10 valid unique images per class** to form a stratified `80% / 10% / 10%` train/validation/test split (`random_state=42`).
- Corrupted/unsupported files and exact or pixel-identical duplicates are quarantined **before** splitting so zero data leakage occurs across partitions.
- Every dataset version is isolated under `backend/storage/datasets/<dataset_id>/` with an associated JSON manifest under `backend/storage/manifests/`.

---

## Installation

### 1. Backend Setup (Python 3.11)

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Frontend Setup (Node.js 18+ / 24)

```powershell
cd frontend
npm install
```

---

## Running the Platform

### Start Backend (`http://127.0.0.1:8000`)

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### Start Frontend (`http://127.0.0.1:5173`)

```powershell
cd frontend
npm run dev
```

Vite proxies `/api` and `/ws` automatically to `127.0.0.1:8000`.

---

## Training Workflow

1. Open **Dataset Management** and upload a Cat/Dog `.zip` archive or import a local directory path.
2. Inspect the `80/10/10` split breakdown, quarantined duplicates/corrupted files, and click **Validate Integrity**.
3. Open **Training Center**, configure epochs, batch size, learning rate, early stopping patience, seed, and training-only data augmentation, then click **Start Training**.
4. Monitor real-time Keras loss/accuracy curves streamed over `WS /ws/training/{experiment_id}`.
5. Evaluate the saved `.keras` checkpoint on the untouched `test` split in **Model Performance**, run live inference in **Live Classification**, inspect `conv2d_3` heatmaps & intermediate feature maps in **Explainability**, and export PDF/CSV/JSON artifacts in **Report Center**.

---

## API Reference

| Method & Path | Description |
|---|---|
| `GET /api/health` | Backend runtime, TensorFlow/Keras versions, and DB health |
| `GET /api/dashboard/overview` | Aggregated dataset, model, training, and test metrics |
| `POST /api/dataset/upload` | Upload ZIP dataset (`Cat/`, `Dog/`) |
| `POST /api/dataset/import-directory` | Import local dataset directory |
| `GET /api/dataset/versions` | List imported dataset versions |
| `GET /api/dataset/overview` | Dataset statistics & split counts |
| `GET /api/dataset/images` | Paginated accepted or quarantined image records |
| `GET /api/dataset/splits` | `80/10/10` split summary & hash-overlap check |
| `POST /api/dataset/validate` | Verify on-disk checksums & zero data leakage |
| `GET /api/dataset/manifest` | View or download JSON manifest |
| `GET /api/model/architecture` | Verified 3-Conv2D architecture & `4,287,809` params |
| `POST /api/model/simulate-convolution` | Real 3×3 convolution, ReLU, and 2×2 max-pooling math |
| `POST /api/train/start` | Launch non-blocking background TensorFlow training |
| `POST /api/train/stop` | Safely stop active training job |
| `GET /api/train/status` | Live or persisted training status |
| `GET /api/train/history` | Epoch-by-epoch training history |
| `GET /api/experiments` | Persisted experiment history & checkpoints |
| `GET /api/evaluate` | Evaluate checkpoint on untouched `test` split |
| `GET /api/evaluate/confusion-matrix` | Test-set confusion matrix |
| `GET /api/evaluate/roc` | ROC & Precision-Recall curves |
| `GET /api/evaluate/misclassified` | Misclassified test samples |
| `POST /api/predict` | Single-image inference (`128×128×3`, `1/255`) |
| `GET /api/predict/history` | Live inference history |
| `POST /api/explain/gradcam` | `conv2d_3` Grad-CAM heatmap & overlay (`Cat` or `Dog`) |
| `POST /api/explain/feature-maps` | Real intermediate filter activations (`conv2d_1..3`) |
| `GET /api/reports/pdf` | Download ReportLab PDF experiment report |
| `GET /api/reports/csv` | Download per-image test predictions CSV |
| `GET /api/reports/json` | Download complete experiment JSON artifact |
| `WS /ws/training/{experiment_id}` | Real-time Keras telemetry stream with reconnection replay |

---

## Testing

### Backend Test Suite (`pytest`)

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest tests -v
```

### Frontend Build & Unit Tests (`tsc`, `vite`, `vitest`)

```powershell
cd frontend
npm run build
npm test
```

---

## Known Limitations

- **Native Windows GPU**: TensorFlow 2.18 (`Keras 3`) runs on **CPU** on native Windows (CUDA GPU support on Windows requires WSL2 or Linux).
- **Minimum Dataset Size**: At least **10 unique valid images per class** are required so the `80/10/10` stratified split populates non-empty Cat and Dog samples in both `val` and `test`.
- **Single Active Training Worker**: Only one training job runs at a time to protect CPU memory and prevent checkpoint contention; previous experiments remain preserved independently in SQLite and `storage/checkpoints/`.
- **Grad-CAM Interpretation**: Grad-CAM visualizes spatial correlation with the `conv2d_3` pre-sigmoid logit and does not constitute causal reasoning.
