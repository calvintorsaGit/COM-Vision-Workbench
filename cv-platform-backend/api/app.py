"""FastAPI application for cv-platform-backend.

Exposes dataset exploration/inspection, preprocessing preview,
model selection, training job orchestration, and MLflow run results.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from dataloader.explore import build_inventory, save as save_inventory
from dataloader.inventory_index import (
    get_file_preview,
    get_pair_diagnostics,
    inspect_folder,
    list_files_in_folder,
)
from dataloader.viewer import ViewerState
from ml.models import list_models_metadata
from ml.preprocessing import PreprocessConfig
from ml.runner import (
    ActiveRunConflictError,
    TrainingJobManager,
    render_preprocess_preview,
)
from ml.trainer import MLflowTracker, TrainingConfig

app = FastAPI(title="CV Platform Backend", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_STATE: ViewerState | None = None
JOB_MANAGER = TrainingJobManager()


def set_state(state: ViewerState | None) -> None:
    """Inject or reset ViewerState (useful for testing)."""
    global _STATE
    _STATE = state


def _default_inventory_path() -> str:
    """INVENTORY_PATH env var, else inventory/ in cwd, else inventory/ at the repo root."""
    env = os.getenv("INVENTORY_PATH")
    if env:
        return env
    candidates = [
        Path("inventory/inventory.json"),
        Path(__file__).resolve().parents[2] / "inventory" / "inventory.json",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(candidates[0])


def get_state() -> ViewerState:
    global _STATE
    if _STATE is None:
        inv_path = _default_inventory_path()
        if not Path(inv_path).exists():
            raise HTTPException(
                status_code=404,
                detail=f"Inventory not found at '{inv_path}'. Run dataloader.explore first.",
            )
        _STATE = ViewerState(inv_path)
    return _STATE


class PreprocessBody(BaseModel):
    image_size: tuple[int, int] = (512, 512)
    tensor_dtype: str = "float32"
    classes_to_train: list[str] = Field(default_factory=list)


class TrainingParamsBody(BaseModel):
    epochs: int = Field(default=10, ge=1)
    batch_size: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    val_split: float = Field(default=0.2, ge=0.0, lt=1.0)
    pretrained: bool = False
    checkpoint_dir: str | None = None
    experiment_name: str = "cv-platform"
    run_name: str | None = None


class PreprocessPreviewRequest(BaseModel):
    folder: str = ""
    model_name: str = "deeplabv3"
    image_size: tuple[int, int] = (512, 512)
    tensor_dtype: str = "float32"
    classes_to_train: list[str] = Field(default_factory=list)
    sample_index: int = Field(default=0, ge=0)


class TrainRequest(BaseModel):
    folder: str = ""
    model_name: str = "deeplabv3"
    preprocess: PreprocessBody | None = None
    training: TrainingParamsBody | None = None
    # Flat fields kept compatible with earlier validation callers
    image_size: tuple[int, int] = (512, 512)
    tensor_dtype: str = "float32"
    classes_to_train: list[str] = Field(default_factory=list)
    epochs: int = Field(default=10, ge=1)
    batch_size: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=1e-4, gt=0)
    val_split: float = Field(default=0.2, ge=0.0, lt=1.0)
    pretrained: bool = False
    checkpoint_dir: str | None = None
    experiment_name: str = "cv-platform"
    run_name: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/summary")
def api_summary() -> dict[str, Any]:
    state = get_state()
    return {
        "source": state.data.get("source"),
        "root": state.data.get("root"),
        "num_dirs": len(state.dirs),
        "num_files": len(state.files),
        "total_size": state.total_size,
        "total_gt_pairs": state.total_gt_pairs,
        "folders": state.folders,
        "source_error": state.source_error,
        "is_connected": state.source is not None,
    }


@app.get("/api/inventory")
def api_inventory() -> dict[str, Any]:
    state = get_state()
    payload = dict(state.data)
    payload["files"] = state.files
    return payload


class RescanRequest(BaseModel):
    source: str | None = None


@app.post("/api/inventory/rescan")
def api_inventory_rescan(req: RescanRequest | None = None) -> dict[str, Any]:
    global _STATE
    state = get_state()
    source_spec = (req.source if req and req.source else None) or state.data.get("source")
    if not source_spec:
        raise HTTPException(status_code=400, detail="No data source configured to rescan.")

    try:
        inv_dict = build_inventory(source_spec, max_depth=None, tree=False)
        inv_path = state.inventory_path
        save_inventory(inv_dict, inv_path.parent)
        # If INVENTORY_PATH uses a custom filename other than inventory.json, keep it in sync
        if inv_path.name != "inventory.json":
            import json
            inv_path.write_text(json.dumps(inv_dict, indent=2), encoding="utf-8")
        new_state = ViewerState(str(inv_path))
        _STATE = new_state
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to rescan source '{source_spec}': {exc}",
        ) from exc

    return {
        "status": "ok",
        "source": new_state.data.get("source"),
        "num_files": len(new_state.files),
        "num_dirs": len(new_state.dirs),
        "total_gt_pairs": new_state.total_gt_pairs,
        "scanned_at": new_state.data.get("scanned_at"),
    }


@app.get("/api/fs/list")
def api_fs_list(path: str = "") -> dict[str, Any]:
    """List subdirectories on the backend host for the in-browser folder picker."""
    if os.name == "nt" and path == "__drives__":
        if hasattr(os, "listdrives"):
            drives = os.listdrives()
        else:
            import string
            drives = [f"{letter}:\\" for letter in string.ascii_uppercase if Path(f"{letter}:\\").exists()]
        return {
            "current": "This PC",
            "parent": None,
            "selectable": False,
            "dirs": [{"name": d, "path": d} for d in drives],
        }

    if not path.strip():
        repo_root = Path(__file__).resolve().parents[2]
        target = repo_root if repo_root.is_dir() else Path.cwd()
    else:
        target = Path(path).expanduser().resolve()

    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {path}")

    dirs: list[dict[str, str]] = []
    try:
        entries = list(target.iterdir())
    except OSError as exc:
        raise HTTPException(status_code=403, detail=f"Cannot read directory '{target}': {exc}") from exc

    for entry in entries:
        try:
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
        except OSError:
            continue

    dirs.sort(key=lambda d: d["name"].lower())
    parent: str | None
    if target.parent != target:
        parent = str(target.parent)
    elif os.name == "nt":
        parent = "__drives__"
    else:
        parent = None

    return {
        "current": str(target),
        "parent": parent,
        "selectable": True,
        "dirs": dirs,
    }


@app.get("/api/files")
def api_files(
    folder: str = "",
    search: str = "",
    mode: str = "folders",
    page: Annotated[int, Query(ge=1)] = 1,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> dict[str, Any]:
    state = get_state()
    return list_files_in_folder(
        state, folder=folder, search=search, mode=mode, page=page, limit=limit
    )


def _maybe_colorize_label_mask(data: bytes) -> bytes | None:
    """Colorize low-value integer label masks (e.g. 0, 1, 2) so they are visible in previews."""
    import io
    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.mode not in ("L", "P", "I;16", "I"):
                return None
            arr = np.array(im)
    except Exception:
        return None

    if arr.ndim != 2 or arr.size == 0:
        return None
    max_val = int(arr.max())
    if max_val == 0 or max_val > 64:
        return None

    palette = np.array(
        [
            [0, 0, 0],
            [16, 185, 129],
            [14, 165, 233],
            [249, 115, 22],
            [236, 72, 153],
            [168, 85, 247],
            [234, 179, 8],
        ],
        dtype=np.uint8,
    )
    rgb = np.zeros((*arr.shape, 3), dtype=np.uint8)
    fg = arr > 0
    idx = ((arr[fg].astype(np.int64) - 1) % (len(palette) - 1)) + 1
    rgb[fg] = palette[idx]

    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


@app.get("/api/raw")
def api_raw(path: Annotated[str, Query(...)], colorize: bool = False) -> Response:
    state = get_state()
    if state.source is None:
        raise HTTPException(
            status_code=503,
            detail=f"TrueNAS unreachable: {state.source_error or 'Data source disconnected'}",
        )
    try:
        data = state.source.read_bytes(path)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=f"Failed to read '{path}': {exc}") from exc

    ext = path.lower().rsplit(".", 1)[-1] if "." in path else ""
    media_type = "application/octet-stream"
    if ext in ("png", "jpg", "jpeg", "webp", "gif"):
        media_type = f"image/{'jpeg' if ext == 'jpg' else ext}"

    if colorize and ext == "png":
        colored = _maybe_colorize_label_mask(data)
        if colored is not None:
            data = colored
            media_type = "image/png"

    return Response(
        content=data,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/preview")
def api_preview(path: Annotated[str, Query(...)]) -> dict[str, Any]:
    state = get_state()
    if state.source is None:
        raise HTTPException(status_code=503, detail="Data source is disconnected")
    try:
        return get_file_preview(state, path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/diagnostics")
def api_diagnostics(
    image_path: Annotated[str, Query(...)],
    mask_path: str = "",
) -> dict[str, Any]:
    state = get_state()
    if state.source is None:
        raise HTTPException(status_code=503, detail="Data source is disconnected")
    try:
        return get_pair_diagnostics(state, image_path=image_path, mask_path=mask_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/dataset/inspect")
def api_dataset_inspect(folder: str = "") -> dict[str, Any]:
    state = get_state()
    return inspect_folder(state, folder=folder)


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return {"models": list_models_metadata()}


@app.post("/api/preprocess/validate")
def api_preprocess_validate(req: TrainRequest) -> dict[str, Any]:
    pre = req.preprocess
    image_size = pre.image_size if pre else req.image_size
    tensor_dtype = pre.tensor_dtype if pre else req.tensor_dtype
    classes = pre.classes_to_train if pre else req.classes_to_train
    cfg = PreprocessConfig(
        model_name=req.model_name,  # type: ignore[arg-type]
        image_size=image_size,
        tensor_dtype=tensor_dtype,  # type: ignore[arg-type]
        classes_to_train=classes,
    )
    return {
        "valid": True,
        "model_name": cfg.model_name,
        "image_size": list(cfg.image_size),
        "tensor_dtype": str(cfg.torch_dtype()),
        "classes_to_train": cfg.classes_to_train,
    }


@app.post("/api/preprocess/preview")
def api_preprocess_preview(req: PreprocessPreviewRequest) -> dict[str, Any]:
    state = get_state()
    try:
        cfg = PreprocessConfig(
            model_name=req.model_name,  # type: ignore[arg-type]
            image_size=req.image_size,
            tensor_dtype=req.tensor_dtype,  # type: ignore[arg-type]
            classes_to_train=req.classes_to_train,
        )
        cfg.torch_dtype()
        return render_preprocess_preview(
            state, folder=req.folder, config=cfg, sample_index=req.sample_index
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/train/start")
def api_train_start(req: TrainRequest) -> dict[str, Any]:
    state = get_state()
    pre = req.preprocess
    trn = req.training

    image_size = pre.image_size if pre else req.image_size
    tensor_dtype = pre.tensor_dtype if pre else req.tensor_dtype
    classes = pre.classes_to_train if pre else req.classes_to_train

    epochs = trn.epochs if trn else req.epochs
    batch_size = trn.batch_size if trn else req.batch_size
    lr = trn.learning_rate if trn else req.learning_rate
    val_split = trn.val_split if trn else req.val_split
    pretrained = trn.pretrained if trn else req.pretrained
    ckpt_dir = (
        (trn.checkpoint_dir if trn else None)
        or req.checkpoint_dir
        or os.getenv("CHECKPOINT_DIR", "checkpoints")
    )
    exp_name = (trn.experiment_name if trn else req.experiment_name) or "cv-platform"
    run_name = trn.run_name if trn else req.run_name

    try:
        pre_cfg = PreprocessConfig(
            model_name=req.model_name,  # type: ignore[arg-type]
            image_size=image_size,
            tensor_dtype=tensor_dtype,  # type: ignore[arg-type]
            classes_to_train=classes,
        )
        pre_cfg.torch_dtype()
        train_cfg = TrainingConfig(
            model_name=req.model_name,
            folder=req.folder.strip("/"),
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            val_split=val_split,
            pretrained=pretrained,
            checkpoint_dir=ckpt_dir,
            experiment_name=exp_name,
            run_name=run_name,
            preprocess=pre_cfg,
        )
        return JOB_MANAGER.start_job(state, train_cfg)
    except ActiveRunConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/train/active")
def api_train_active() -> dict[str, Any]:
    return {"active": JOB_MANAGER.get_active_job()}


@app.get("/api/train/{run_id}/status")
def api_train_status(run_id: str) -> dict[str, Any]:
    job = JOB_MANAGER.get_status(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return job


@app.post("/api/train/{run_id}/stop")
def api_train_stop(run_id: str) -> dict[str, Any]:
    job = JOB_MANAGER.stop_job(run_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return job


@app.get("/api/results/runs")
def api_results_runs() -> dict[str, Any]:
    jobs = JOB_MANAGER.list_jobs()
    seen_mlflow_ids = {j["mlflow_run_id"] for j in jobs if j.get("mlflow_run_id")}

    unified: list[dict[str, Any]] = [
        {
            "run_id": j["run_id"],
            "mlflow_run_id": j.get("mlflow_run_id"),
            "model_name": j["model_name"],
            "folder": j.get("folder") or "(root)",
            "task": j.get("task"),
            "status": j["status"],
            "epochs": j["epochs"],
            "current_epoch": j["current_epoch"],
            "train_loss": j.get("train_loss"),
            "val_loss": j.get("val_loss"),
            "primary_metric_name": j.get("primary_metric_name"),
            "primary_metric_value": j.get("primary_metric_value"),
            "best_metric": j.get("best_metric"),
            "classes": j.get("classes", []),
            "started_at": j.get("started_at"),
            "checkpoint_path": j.get("checkpoint_path"),
        }
        for j in jobs
    ]

    try:
        ml_runs = MLflowTracker().list_runs()
    except Exception:
        ml_runs = []

    for r in ml_runs:
        ml_id = str(r.get("run_id", ""))
        if not ml_id or ml_id in seen_mlflow_ids:
            continue
        best_val = r.get("metrics.val_miou") or r.get("metrics.val_map50") or None
        metric_name = (
            "val_map50"
            if r.get("params.model_name") == "faster_rcnn"
            else "val_miou"
        )
        classes_raw = str(r.get("params.classes_to_train", ""))
        unified.append(
            {
                "run_id": ml_id[:12],
                "mlflow_run_id": ml_id,
                "model_name": r.get("params.model_name", ""),
                "folder": r.get("params.folder", "(root)"),
                "task": "detection" if r.get("params.model_name") == "faster_rcnn" else "segmentation",
                "status": str(r.get("status", "FINISHED")).lower(),
                "epochs": r.get("params.epochs", ""),
                "current_epoch": r.get("params.epochs", ""),
                "train_loss": r.get("metrics.train_loss") or None,
                "val_loss": r.get("metrics.val_loss") or None,
                "primary_metric_name": metric_name,
                "primary_metric_value": best_val if best_val != "" else None,
                "best_metric": best_val if best_val != "" else None,
                "classes": [c for c in classes_raw.split(",") if c and c != "all"],
                "started_at": r.get("start_time", ""),
                "checkpoint_path": (
                    str(ckpt)
                    if (ckpt := _resolve_run_checkpoint(str(r.get("params.run_id") or ml_id[:12])))
                    else None
                ),
            }
        )

    return {
        "runs": unified,
        "mlflow_ui_url": os.getenv("MLFLOW_UI_URL", "http://localhost:5000"),
    }


def _resolve_run_checkpoint(run_id: str) -> Path | None:
    """Locate best.pt (or latest epoch_*.pt) for a run ID."""
    job = JOB_MANAGER.get_status(run_id)
    if job and job.get("checkpoint_path"):
        p = Path(job["checkpoint_path"])
        if p.exists():
            return p

    ckpt_root = Path(os.getenv("CHECKPOINT_DIR", "checkpoints"))
    run_dir = ckpt_root / run_id
    if not run_dir.is_dir():
        return None
    best = run_dir / "best.pt"
    if best.exists():
        return best
    epochs = sorted(run_dir.glob("epoch_*.pt"))
    return epochs[-1] if epochs else None


def _infer_model_from_state_dict(state_dict: dict[str, Any]) -> tuple[str, int]:
    """Infer (model_name, num_classes) from saved state_dict keys."""
    if "classifier.4.weight" in state_dict:
        return "deeplabv3", int(state_dict["classifier.4.weight"].shape[0])
    if "decode_head.classifier.weight" in state_dict:
        return "segformer", int(state_dict["decode_head.classifier.weight"].shape[0])
    if "roi_heads.box_predictor.cls_score.weight" in state_dict:
        return "faster_rcnn", int(state_dict["roi_heads.box_predictor.cls_score.weight"].shape[0])
    raise ValueError("Could not infer model architecture from checkpoint state_dict.")


@app.get("/api/results/runs/{run_id}/download")
def api_download_checkpoint(run_id: str) -> FileResponse:
    ckpt_path = _resolve_run_checkpoint(run_id)
    if ckpt_path is None:
        raise HTTPException(status_code=404, detail=f"Checkpoint not found for run '{run_id}'.")
    job = JOB_MANAGER.get_status(run_id)
    prefix = job["model_name"] if job and job.get("model_name") else "model"
    return FileResponse(
        path=str(ckpt_path),
        media_type="application/octet-stream",
        filename=f"{prefix}_{run_id}.pt",
    )


@app.get("/api/results/runs/{run_id}/export")
def api_export_model(
    run_id: str,
    format: Annotated[str, Query()] = "torchscript",
    image_size: Annotated[int, Query(ge=32, le=2048)] = 256,
) -> FileResponse:
    import importlib.util
    import torch
    from ml.models import build_model, get_model_spec

    fmt = format.lower().strip()
    if fmt not in ("torchscript", "onnx"):
        raise HTTPException(status_code=400, detail=f"Unsupported export format '{format}'. Use 'torchscript' or 'onnx'.")

    if fmt == "onnx" and importlib.util.find_spec("onnx") is None:
        raise HTTPException(
            status_code=400,
            detail="ONNX export requires the 'onnx' package. Install it with: pip install onnx",
        )

    ckpt_path = _resolve_run_checkpoint(run_id)
    if ckpt_path is None:
        raise HTTPException(status_code=404, detail=f"Checkpoint not found for run '{run_id}'.")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = payload.get("model_state_dict") or payload
    model_name, num_classes = _infer_model_from_state_dict(state_dict)

    spec = get_model_spec(model_name)
    model = build_model(model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(state_dict)
    model.eval()

    class _SegWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module, name: str) -> None:
            super().__init__()
            self.inner = inner
            self.name = name

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.inner(x)
            return out.logits if self.name == "segformer" else out["out"]

    export_module: torch.nn.Module = (
        model if spec.task == "detection" else _SegWrapper(model, model_name).eval()
    )
    dummy = torch.randn(1, 3, image_size, image_size)

    if fmt == "torchscript":
        out_path = ckpt_path.parent / "model.torchscript.pt"
        if spec.task == "detection":
            scripted = torch.jit.script(export_module)
        else:
            with torch.no_grad():
                scripted = torch.jit.trace(export_module, dummy)
        torch.jit.save(scripted, str(out_path))
        return FileResponse(
            path=str(out_path),
            media_type="application/octet-stream",
            filename=f"{model_name}_{run_id}.torchscript.pt",
        )

    out_path = ckpt_path.parent / "model.onnx"
    with torch.no_grad():
        torch.onnx.export(
            export_module,
            dummy if spec.task != "detection" else [dummy[0]],
            str(out_path),
            input_names=["input"],
            output_names=["logits"] if spec.task != "detection" else ["boxes", "labels", "scores"],
            opset_version=17,
            dynamo=False,
        )
    return FileResponse(
        path=str(out_path),
        media_type="application/octet-stream",
        filename=f"{model_name}_{run_id}.onnx",
    )
