"""Training configuration, checkpoint management, and MLflow tracking."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .preprocessing import PreprocessConfig


@dataclass
class TrainingConfig:
    """Configuration for a model training run."""

    model_name: str = "deeplabv3"
    dataset_path: str = "inventory/inventory.json"
    folder: str = ""
    epochs: int = 10
    batch_size: int = 4
    learning_rate: float = 1e-4
    val_split: float = 0.2
    num_classes: int = 2
    pretrained: bool = False
    seed: int = 42
    experiment_name: str = "cv-platform"
    run_name: str | None = None
    checkpoint_dir: str = "checkpoints"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)


class CheckpointManager:
    """Saves and loads model checkpoints under a run-scoped directory."""

    def __init__(self, base_dir: str | Path = "checkpoints") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        run_id: str,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        metrics: dict[str, float] | None = None,
        is_best: bool = False,
    ) -> Path:
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "metrics": metrics or {},
        }
        if optimizer is not None:
            payload["optimizer_state_dict"] = optimizer.state_dict()

        ckpt_path = run_dir / f"epoch_{epoch:03d}.pt"
        torch.save(payload, ckpt_path)
        if is_best:
            torch.save(payload, run_dir / "best.pt")
        return ckpt_path


class MLflowTracker:
    """Thin wrapper around MLflow for logging params, metrics, and checkpoints."""

    def __init__(
        self,
        experiment_name: str = "cv-platform",
        tracking_uri: str | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        env_uri = os.getenv("MLFLOW_TRACKING_URI")
        self.tracking_uri = tracking_uri or env_uri or Path("mlruns").resolve().as_uri()

    def start_run(self, config: TrainingConfig) -> Any:
        import mlflow

        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        run = mlflow.start_run(run_name=config.run_name)
        flat_params = {
            "model_name": config.model_name,
            "folder": config.folder or "(root)",
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "val_split": config.val_split,
            "num_classes": config.num_classes,
            "pretrained": str(config.pretrained),
            "image_size": f"{config.preprocess.image_size[0]}x{config.preprocess.image_size[1]}",
            "tensor_dtype": config.preprocess.tensor_dtype,
            "classes_to_train": ",".join(config.preprocess.classes_to_train) or "all",
        }
        mlflow.log_params(flat_params)
        return run

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        import mlflow

        mlflow.log_metrics(metrics, step=step)

    def log_checkpoint(self, ckpt_path: Path) -> None:
        import mlflow

        mlflow.log_artifact(str(ckpt_path), artifact_path="checkpoints")

    def end_run(self) -> None:
        import mlflow

        mlflow.end_run()

    def list_runs(self, max_results: int = 25) -> list[dict[str, Any]]:
        import mlflow

        mlflow.set_tracking_uri(self.tracking_uri)
        exp = mlflow.get_experiment_by_name(self.experiment_name)
        if exp is None:
            return []
        df = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=max_results)
        if df.empty:
            return []
        records = df.fillna("").to_dict(orient="records")
        cleaned: list[dict[str, Any]] = []
        for row in records:
            out_row: dict[str, Any] = {}
            for k, v in row.items():
                if hasattr(v, "isoformat"):
                    out_row[k] = v.isoformat()
                elif isinstance(v, (str, int, float, bool)) or v is None:
                    out_row[k] = v
                else:
                    out_row[k] = str(v)
            cleaned.append(out_row)
        return cleaned
