# CV Platform

A local/NAS computer vision platform for exploring datasets, inspecting ground-truth masks and bounding boxes, training segmentation and object detection models, and tracking runs with MLflow.

## Features

- **Dataset Explorer:** Browse local folders or TrueNAS datasets, preview images, ground-truth segmentation masks (side-by-side & overlay blend), JSON bounding boxes, and CSV/JSON files.
- **In-Browser Folder Picker:** Switch dataset directories directly from the UI via **Change Source** → **Browse...**.
- **Model Training:** Train **DeepLabV3**, **SegFormer** (segmentation), and **Faster R-CNN** (object detection) with live loss/metric charts.
- **Experiment Tracking:** Logs parameters, metrics, and checkpoints to **MLflow**.

## Preview

### Dataset Explorer
![Dataset Explorer](docs/images/datasets.png)

### Model Training
![Model Training](docs/images/train.png)

### Training Runs
![Training Runs](docs/images/runs.png)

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

Generate the built-in synthetic dataset and index it:

```powershell
cd cv-platform-backend
python -m dataloader.synthetic --out ..\synthetic_data
python -m dataloader.explore ..\synthetic_data --out ..\inventory
```

Or point `dataloader.explore` at any local folder (you can also switch folders later in the UI via **Change Source** → **Browse...**).

#### Supported Dataset Formats

- **Browsing & Previewing (`Datasets` tab):**  
  Any local folder (or TrueNAS path) with `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.csv`, `.json`, `.npy`, or `.txt` files.
- **Training (`Train` tab):** requires paired ground truth in one of two formats:
  - **Segmentation (`DeepLabV3`, `SegFormer`):**  
    Images in `images/` (or `image/`) paired by filename stem with `.png` masks in `masks/`, `mask/`, or `FinalImageMask_<ClassName>/` (supports binary `0/255` and integer label-ID `0, 1, 2...` masks).
    ```text
    my_dataset/
    ├── images/   # frame_0001.png, ...
    └── masks/    # frame_0001_mask.png (or frame_0001.png)
    ```
  - **Object Detection (`Faster R-CNN`):**  
    Images in `images/` (or `image/`) paired by filename stem with per-image `.json` files in `annotations/` (or `labels/`):
    ```text
    my_dataset/
    ├── images/       # frame_0001.png, ...
    └── annotations/  # frame_0001.json -> {"image": "...", "objects": [{"bbox": [x, y, w, h], "label": "class"}]}
    ```
  *(Note: folders without paired masks or JSON bounding boxes — e.g. classification-only folders, `.csv`, or `.npy` — are browse-only.)*

For a real public dataset, you can download the [Penn-Fudan Pedestrian Dataset](https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip) and rename `PNGImages/` → `images/` and `PedMasks/` → `masks/`.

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
