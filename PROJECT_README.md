# CV Platform

Computer vision data exploration, preprocessing, training, and experiment tracking platform built on top of a TrueNAS / local dataloader.

## Architecture

```text
cv-platform/
├── cv-platform-backend/          # Python ML core, dataloader, and FastAPI server
│   ├── api/                      # FastAPI endpoints (/api/summary, /api/models, /api/results/runs, ...)
│   ├── dataloader/               # TrueNAS / local sources, inventory explorer, PyTorch datasets
│   ├── ml/                       # Preprocessing (DeepLabV3, SegFormer, Faster R-CNN), model registry, MLflow & checkpoints
│   ├── tests/                    # Unit tests (dataloader + ML pipeline)
│   ├── demo.py
│   ├── Dockerfile
│   └── requirements.txt
├── cv-platform-frontend/         # React + TypeScript + Vite UI
│   ├── src/
│   ├── Dockerfile
│   ├── nginx.conf
│   └── package.json
└── cv-platform-infrastructure/   # Docker Compose, MLflow, environment config, deploy scripts
    ├── docker-compose.yml
    ├── .env.example
    └── scripts/deploy.sh
```

## Quick Start (Local Development)

### 1. Environment Variables
Copy the example environment file to the project root and fill in your TrueNAS credentials:

```powershell
copy cv-platform-infrastructure\.env.example .env
```

> Keep `https://` for `TRUENAS_HOST` — TrueNAS revokes API keys sent over plain HTTP.

### 2. Backend (`cv-platform-backend`)

```powershell
cd cv-platform-backend
pip install -r requirements.txt

# Generate synthetic data & build a local inventory
python -m dataloader.synthetic --out ..\synthetic_data
python -m dataloader.explore ..\synthetic_data --tree
python demo.py --inventory ..\inventory\inventory.json

# Run FastAPI server (or legacy viewer: python -m dataloader.viewer)
uvicorn api.app:app --reload --port 8000
```

Run backend tests:
```powershell
cd cv-platform-backend
python -m unittest discover -s tests -p "test_*.py"
```

### 3. Frontend (`cv-platform-frontend`)

```powershell
cd cv-platform-frontend
npm install
npm run dev
```

Opens at `http://127.0.0.1:5173` (with `/api` and `/preview` proxied to `http://127.0.0.1:8000`).

Run frontend tests:
```powershell
cd cv-platform-frontend
npm test
```

## Exploring TrueNAS

```powershell
cd cv-platform-backend
python -m dataloader.explore --datasets
python -m dataloader.explore nas:/mnt/<pool>/<dataset> --max-depth 2 --tree
python -m dataloader.explore nas:/mnt/<pool>/<dataset>
```

## Docker Compose (`cv-platform-infrastructure`)

Run the full stack (`frontend`, `backend`, and `mlflow`):

```bash
cd cv-platform-infrastructure
docker compose --env-file ../.env up -d --build
```

- Frontend UI: `http://localhost:3000`
- Backend API: `http://localhost:8000/docs`
- MLflow UI: `http://localhost:5000`

## Documentation

- [MLflow Setup & Usage Guide](docs/mlflow-setup-and-usage.md) — local file store, standalone server, Docker Compose setup, logged parameters/metrics/checkpoints, and troubleshooting.
- [Candidate Models Overview](docs/candidate-models.md) — comparison of **DeepLabV3**, **SegFormer**, and **Faster R-CNN** workflows and recommended image sizes.
- [Development Plan & Strategy](plan-strategy.md) — UI-first roadmap and architecture notes.
