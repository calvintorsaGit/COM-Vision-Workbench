# CV Platform

A local/NAS computer vision platform for exploring datasets, inspecting ground-truth masks and bounding boxes, training segmentation and object detection models, and tracking runs with MLflow.

## Features

- **Dataset Explorer:** Browse local folders or TrueNAS datasets, preview images, ground-truth segmentation masks (side-by-side & overlay blend), JSON bounding boxes, and CSV/JSON files.
- **In-Browser Folder Picker:** Switch dataset directories directly from the UI via **Change Source** → **Browse...**.
- **Model Training:** Train **DeepLabV3**, **SegFormer** (segmentation), and **Faster R-CNN** (object detection) with live loss/metric charts.
- **Experiment Tracking:** Logs parameters, metrics, and checkpoints to **MLflow**.

## Quick Start

### 1. Environment Setup

Copy the example environment file (only needed if connecting to TrueNAS or custom MLflow):

```powershell
copy .env.example .env
```

### 2. Install Dependencies

```powershell
npm run setup
```

### 3. Prepare a Dataset

Index a local dataset folder (e.g. `datasets/` or `synthetic_data/`):

```powershell
cd cv-platform-backend
python -m dataloader.explore ..\datasets --out ..\inventory
```

*(Supported layouts: `images/` + `masks/` for segmentation, or `images/` + `annotations/*.json` for detection.)*

### 4. Run the App

From the repository root:

```powershell
npm run dev
```

- **Web UI:** `http://127.0.0.1:5173`
- **Backend API Docs:** `http://127.0.0.1:8000/docs`
- **MLflow UI:** `http://127.0.0.1:5000`

## Docker Compose

Run the full stack (`frontend`, `backend`, `mlflow`):

```bash
cd cv-platform-infrastructure
docker compose --env-file ../.env up -d --build
```

- **Frontend:** `http://localhost:3000`
- **Backend API:** `http://localhost:8000/docs`
- **MLflow UI:** `http://localhost:5000`

## Tests

```powershell
npm test
```

## Project Structure

```text
├── cv-platform-backend/         # FastAPI server, dataloader, PyTorch training & MLflow
├── cv-platform-frontend/        # React + TypeScript + Vite + Tailwind UI
├── cv-platform-infrastructure/  # Docker Compose & deploy scripts
├── docs/                        # Documentation
└── scripts/                     # Dev task runner (npm run dev)
```
