"""Folder-scoped training dataset, task-dispatched train/eval loops, preview rendering, and job manager."""

from __future__ import annotations

import base64
import copy
import io
import threading
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from dataloader.inventory_index import (
    collect_folder_samples,
    load_json_boxes,
    load_merged_mask,
)
from .models import build_model, get_model_spec
from .preprocessing import PreprocessConfig, preprocess_sample
from .trainer import CheckpointManager, MLflowTracker, TrainingConfig

_PALETTE: list[tuple[int, int, int]] = [
    (68, 147, 248),
    (63, 185, 80),
    (248, 81, 73),
    (210, 153, 34),
    (163, 113, 247),
    (57, 211, 211),
]


class ActiveRunConflictError(RuntimeError):
    """Raised when starting a run while another training job is still active."""


class FolderTrainingDataset(Dataset):
    """PyTorch Dataset scoped to paired samples inside a single inspected folder."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        source: Any,
        annotation_type: str,
        preprocess_config: PreprocessConfig,
        class_id_map: dict[str, int],
    ) -> None:
        self.samples = samples
        self.source = source
        self.annotation_type = annotation_type
        self.class_id_map = class_id_map
        if preprocess_config.model_name == "faster_rcnn":
            # TorchVision Faster R-CNN handles normalization internally on [0, 1] float32 images.
            self.preprocess_config = replace(
                preprocess_config, normalize=False, tensor_dtype="float32"
            )
        else:
            self.preprocess_config = preprocess_config

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Any]:
        sample = self.samples[idx]
        raw_img = self.source.read_bytes(sample["image"]["path"])
        with Image.open(io.BytesIO(raw_img)) as im:
            rgb_img = im.convert("RGB")
            img_w, img_h = rgb_img.size

            if self.annotation_type == "masks":
                mask_img = load_merged_mask(
                    self.source, sample, self.class_id_map, (img_w, img_h)
                )
                return preprocess_sample(
                    rgb_img, mask_img, self.preprocess_config, self.class_id_map
                )

            if self.annotation_type == "json_boxes" and sample.get("json") is not None:
                target_dict = load_json_boxes(
                    self.source, sample["json"], self.class_id_map
                )
                return preprocess_sample(
                    rgb_img, target_dict, self.preprocess_config, self.class_id_map
                )

        raise ValueError(f"Unsupported annotation_type '{self.annotation_type}' for training.")


def _detection_collate(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    return [item[0] for item in batch], [item[1] for item in batch]


def compute_segmentation_metrics(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> tuple[float, float]:
    """Compute (mIoU, pixel_accuracy) over classes present in union."""
    preds_flat = preds.reshape(-1)
    targets_flat = targets.reshape(-1)
    if targets_flat.numel() == 0:
        return 0.0, 0.0

    pixel_acc = float((preds_flat == targets_flat).float().mean().item())
    ious: list[float] = []
    for cls_id in range(num_classes):
        pred_c = preds_flat == cls_id
        tgt_c = targets_flat == cls_id
        union = int((pred_c | tgt_c).sum().item())
        if union == 0:
            continue
        inter = int((pred_c & tgt_c).sum().item())
        ious.append(inter / union)
    miou = float(sum(ious) / len(ious)) if ious else 0.0
    return miou, pixel_acc


def compute_segmentation_miou(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> float:
    """Compute mean IoU across classes present in predictions or targets."""
    miou, _ = compute_segmentation_metrics(preds, targets, num_classes)
    return miou


def _box_iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=torch.float32)
    x1 = torch.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = torch.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = torch.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = torch.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0) * (
        boxes_a[:, 3] - boxes_a[:, 1]
    ).clamp(min=0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0) * (
        boxes_b[:, 3] - boxes_b[:, 1]
    ).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-6)


def compute_detection_map50(
    pred_list: list[dict[str, torch.Tensor]],
    target_list: list[dict[str, torch.Tensor]],
    iou_thresh: float = 0.5,
) -> float:
    """Greedy IoU@0.5 F1/precision-style score averaged across GT classes."""
    class_scores: list[float] = []
    all_gt_labels = sorted(
        {
            int(lbl)
            for t in target_list
            for lbl in t.get("labels", torch.empty(0)).tolist()
        }
    )
    if not all_gt_labels:
        return 0.0

    for cid in all_gt_labels:
        tp = 0
        fp = 0
        fn = 0
        for pred, tgt in zip(pred_list, target_list):
            p_mask = pred.get("labels", torch.empty(0)) == cid
            t_mask = tgt.get("labels", torch.empty(0)) == cid
            p_boxes = pred.get("boxes", torch.zeros((0, 4)))[p_mask]
            p_scores = pred.get("scores", torch.ones((p_boxes.shape[0],)))[p_mask]
            t_boxes = tgt.get("boxes", torch.zeros((0, 4)))[t_mask]

            if p_boxes.shape[0] > 0:
                order = torch.argsort(p_scores, descending=True)
                p_boxes = p_boxes[order]

            matched_gt: set[int] = set()
            ious = _box_iou_matrix(p_boxes, t_boxes)
            for p_idx in range(p_boxes.shape[0]):
                if t_boxes.shape[0] == 0:
                    fp += 1
                    continue
                row = ious[p_idx]
                best_gt = int(torch.argmax(row).item())
                if float(row[best_gt].item()) >= iou_thresh and best_gt not in matched_gt:
                    matched_gt.add(best_gt)
                    tp += 1
                else:
                    fp += 1
            fn += int(t_boxes.shape[0]) - len(matched_gt)

        denom = tp + fp + fn
        class_scores.append(tp / denom if denom > 0 else 0.0)

    return float(sum(class_scores) / len(class_scores)) if class_scores else 0.0


def _maybe_freeze_bn(model: nn.Module, batch_size: int) -> None:
    if batch_size == 1:
        for mod in model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
                mod.eval()


def _prepare_amp(
    device: str, tensor_dtype: str
) -> tuple[bool, torch.dtype | None, bool]:
    """Return (use_autocast, autocast_dtype, cast_input_to_fp32_on_cpu)."""
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if is_cuda and tensor_dtype in ("float16", "bfloat16"):
        dt = torch.float16 if tensor_dtype == "float16" else torch.bfloat16
        return True, dt, False
    if not is_cuda and tensor_dtype == "bfloat16":
        return True, torch.bfloat16, False
    if not is_cuda and tensor_dtype == "float16":
        return False, None, True
    return False, None, False


def _forward_seg_logits(
    model: nn.Module, model_name: str, x: torch.Tensor, target_hw: tuple[int, int]
) -> torch.Tensor:
    if model_name == "segformer":
        logits = model(pixel_values=x).logits
        if logits.shape[-2:] != target_hw:
            logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
        return logits
    out = model(x)
    logits = out["out"] if isinstance(out, dict) else out
    if logits.shape[-2:] != target_hw:
        logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
    return logits


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    task: str,
    stop_event: threading.Event | None = None,
    on_batch: Any | None = None,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    device = config.device
    use_amp, amp_dtype, cast_cpu_fp32 = _prepare_amp(
        device, config.preprocess.tensor_dtype
    )
    autocast_device = "cuda" if device.startswith("cuda") else "cpu"

    total_batches = len(loader)
    total_loss = 0.0
    steps = 0
    for batch_idx, (batch_x, batch_y) in enumerate(loader, start=1):
        if stop_event is not None and stop_event.is_set():
            break

        optimizer.zero_grad(set_to_none=True)
        if task == "detection":
            images = [img.to(device=device, dtype=torch.float32) for img in batch_x]
            targets = [
                {k: v.to(device) for k, v in t.items()} for t in batch_y
            ]
            _maybe_freeze_bn(model, len(images))
            if use_amp and amp_dtype is not None:
                with torch.autocast(device_type=autocast_device, dtype=amp_dtype):
                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())
            else:
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
        else:
            x = batch_x.to(device)
            if cast_cpu_fp32:
                x = x.float()
            y = batch_y.to(device=device, dtype=torch.long)
            _maybe_freeze_bn(model, x.shape[0])
            if use_amp and amp_dtype is not None:
                with torch.autocast(device_type=autocast_device, dtype=amp_dtype):
                    logits = _forward_seg_logits(
                        model, config.model_name, x, (y.shape[-2], y.shape[-1])
                    )
                    loss = F.cross_entropy(logits, y)
            else:
                logits = _forward_seg_logits(
                    model, config.model_name, x.float() if x.dtype != torch.float32 and not use_amp else x, (y.shape[-2], y.shape[-1])
                )
                loss = F.cross_entropy(logits, y)

        loss.backward()
        optimizer.step()
        batch_loss = float(loss.item())
        total_loss += batch_loss
        steps += 1
        if on_batch is not None:
            on_batch(batch_idx, total_batches, batch_loss)

    return round(total_loss / max(steps, 1), 6)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    config: TrainingConfig,
    task: str,
) -> tuple[dict[str, float], str]:
    """Run validation loop and return (metrics_dict, primary_metric_key)."""
    model.eval()
    device = config.device
    use_amp, amp_dtype, cast_cpu_fp32 = _prepare_amp(
        device, config.preprocess.tensor_dtype
    )
    autocast_device = "cuda" if device.startswith("cuda") else "cpu"

    if task == "detection":
        all_preds: list[dict[str, torch.Tensor]] = []
        all_targets: list[dict[str, torch.Tensor]] = []
        for batch_x, batch_y in loader:
            images = [img.to(device=device, dtype=torch.float32) for img in batch_x]
            preds = model(images)
            all_preds.extend(
                [{k: v.cpu() for k, v in p.items()} for p in preds]
            )
            all_targets.extend(
                [{k: v.cpu() for k, v in t.items()} for t in batch_y]
            )
        map50 = round(compute_detection_map50(all_preds, all_targets), 4)
        return {"val_map50": map50}, "val_map50"

    total_loss = 0.0
    steps = 0
    all_seg_preds: list[torch.Tensor] = []
    all_seg_targets: list[torch.Tensor] = []
    for batch_x, batch_y in loader:
        x = batch_x.to(device)
        if cast_cpu_fp32 or (not use_amp and x.dtype != torch.float32):
            x = x.float()
        y = batch_y.to(device=device, dtype=torch.long)
        if use_amp and amp_dtype is not None:
            with torch.autocast(device_type=autocast_device, dtype=amp_dtype):
                logits = _forward_seg_logits(
                    model, config.model_name, x, (y.shape[-2], y.shape[-1])
                )
                loss = F.cross_entropy(logits, y)
        else:
            logits = _forward_seg_logits(
                model, config.model_name, x, (y.shape[-2], y.shape[-1])
            )
            loss = F.cross_entropy(logits, y)
        total_loss += float(loss.item())
        steps += 1
        all_seg_preds.append(logits.argmax(dim=1).cpu())
        all_seg_targets.append(y.cpu())

    preds_cat = torch.cat(all_seg_preds, dim=0)
    targets_cat = torch.cat(all_seg_targets, dim=0)
    miou, pixel_acc = compute_segmentation_metrics(
        preds_cat, targets_cat, config.num_classes
    )
    return {
        "val_loss": round(total_loss / max(steps, 1), 6),
        "val_miou": round(miou, 4),
        "val_pixel_acc": round(pixel_acc, 4),
    }, "val_miou"


def render_preprocess_preview(
    state: Any,
    folder: str,
    config: PreprocessConfig,
    sample_index: int = 0,
) -> dict[str, Any]:
    """Preprocess one sample from `folder` and render a visual PNG preview."""
    if state.source is None:
        raise RuntimeError("Data source is disconnected.")

    collected = collect_folder_samples(state, folder)
    samples = collected["samples"]
    if not samples:
        raise ValueError(
            f"No paired samples found in folder '{folder or '(root)'}'."
        )

    idx = max(0, min(int(sample_index), len(samples) - 1))
    sample = samples[idx]
    discovered_classes: list[str] = collected["classes"]
    selected_classes = (
        [c for c in config.classes_to_train if c in discovered_classes]
        if config.classes_to_train
        else discovered_classes
    )
    if not selected_classes and discovered_classes:
        selected_classes = discovered_classes
    class_id_map = {name: i + 1 for i, name in enumerate(selected_classes)}
    id_to_name = {i: name for name, i in class_id_map.items()}

    raw_bytes = state.source.read_bytes(sample["image"]["path"])
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb_img = im.convert("RGB")
        orig_w, orig_h = rgb_img.size

        if collected["annotation_type"] == "masks":
            raw_target: Any = load_merged_mask(
                state.source, sample, class_id_map, (orig_w, orig_h)
            )
        elif collected["annotation_type"] == "json_boxes" and sample.get("json"):
            raw_target = load_json_boxes(state.source, sample["json"], class_id_map)
        else:
            raw_target = None

        effective_cfg = (
            replace(config, normalize=False, tensor_dtype="float32")
            if config.model_name == "faster_rcnn"
            else config
        )
        img_t, target_out = preprocess_sample(
            rgb_img, raw_target, effective_cfg, class_id_map
        )

        target_h, target_w = config.image_size
        vis_img = rgb_img.resize((target_w, target_h), Image.BILINEAR).convert("RGBA")

        if isinstance(target_out, dict) and "boxes" in target_out:
            draw = ImageDraw.Draw(vis_img)
            boxes = target_out["boxes"].tolist()
            labels = target_out["labels"].tolist()
            for box, lbl in zip(boxes, labels):
                color = _PALETTE[(int(lbl) - 1) % len(_PALETTE)] + (255,)
                draw.rectangle(box, outline=color, width=2)
                lbl_name = id_to_name.get(int(lbl), str(lbl))
                draw.text((box[0] + 2, max(0, box[1] - 12)), lbl_name, fill=color)
            target_summary: dict[str, Any] = {
                "type": "boxes",
                "num_boxes": len(boxes),
                "classes_present": sorted(
                    {id_to_name.get(int(l), str(l)) for l in labels}
                ),
            }
        elif isinstance(target_out, torch.Tensor):
            mask_np = target_out.cpu().numpy()
            overlay_np = np.zeros((target_h, target_w, 4), dtype=np.uint8)
            present_ids = [int(c) for c in np.unique(mask_np) if int(c) > 0]
            for cid in present_ids:
                color = _PALETTE[(cid - 1) % len(_PALETTE)]
                overlay_np[mask_np == cid] = (*color, 128)
            overlay_img = Image.fromarray(overlay_np, mode="RGBA")
            vis_img = Image.alpha_composite(vis_img, overlay_img)
            target_summary = {
                "type": "mask",
                "shape": list(target_out.shape),
                "classes_present": [id_to_name.get(cid, str(cid)) for cid in present_ids],
            }
        else:
            target_summary = {"type": "none"}

        buf = io.BytesIO()
        vis_img.convert("RGB").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "sample_name": sample["image"]["name"],
        "sample_index": idx,
        "total_samples": len(samples),
        "image_base64": f"data:image/png;base64,{b64}",
        "tensor_shape": list(img_t.shape),
        "tensor_dtype": str(img_t.dtype),
        "target_summary": target_summary,
    }


class TrainingJobManager:
    """Thread-safe manager allowing one active training run at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._stop_events: dict[str, threading.Event] = {}

    def start_job(self, state: Any, config: TrainingConfig) -> dict[str, Any]:
        if state.source is None:
            raise ValueError("Data source is disconnected; cannot load training files.")

        spec = get_model_spec(config.model_name)
        collected = collect_folder_samples(state, config.folder)
        if not collected["trainable"] or not collected["samples"]:
            raise ValueError(
                f"Folder '{config.folder or '(root)'}' has no paired masks or box annotations."
            )

        discovered_classes: list[str] = collected["classes"]
        requested_classes = list(config.preprocess.classes_to_train)
        if requested_classes:
            selected_classes = [c for c in requested_classes if c in discovered_classes]
            if not selected_classes:
                raise ValueError(
                    f"None of the selected classes {requested_classes} exist in folder classes {discovered_classes}."
                )
        else:
            selected_classes = list(discovered_classes)

        class_id_map = {name: i + 1 for i, name in enumerate(selected_classes)}
        effective_cfg = copy.deepcopy(config)
        effective_cfg.preprocess.classes_to_train = selected_classes
        effective_cfg.num_classes = max(2, len(selected_classes) + 1)

        with self._lock:
            for existing in self._jobs.values():
                if existing["status"] in ("queued", "running"):
                    raise ActiveRunConflictError(
                        f"Training run '{existing['run_id']}' is already {existing['status']}."
                    )

            run_id = uuid.uuid4().hex[:12]
            if not effective_cfg.run_name:
                effective_cfg.run_name = f"{effective_cfg.model_name}-{run_id[:6]}"

            primary_metric_name = "val_map50" if spec.task == "detection" else "val_miou"
            job: dict[str, Any] = {
                "run_id": run_id,
                "status": "queued",
                "stage": "queued",
                "folder": effective_cfg.folder,
                "model_name": effective_cfg.model_name,
                "task": spec.task,
                "classes": selected_classes,
                "epochs": effective_cfg.epochs,
                "current_epoch": 0,
                "current_step": 0,
                "total_steps": 0,
                "train_loss": None,
                "val_loss": None,
                "primary_metric_name": primary_metric_name,
                "primary_metric_value": None,
                "best_metric": None,
                "history": [],
                "logs": [],
                "mlflow_run_id": None,
                "mlflow_warning": None,
                "checkpoint_path": None,
                "error": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
            }
            stop_event = threading.Event()
            self._jobs[run_id] = job
            self._stop_events[run_id] = stop_event

        self._append_log(
            run_id,
            f"Queued {effective_cfg.model_name} on '{effective_cfg.folder or '(root)'}' "
            f"(size={effective_cfg.preprocess.image_size[0]}x{effective_cfg.preprocess.image_size[1]}, "
            f"epochs={effective_cfg.epochs}, batch_size={effective_cfg.batch_size})",
        )

        worker = threading.Thread(
            target=self._execute_job,
            args=(
                run_id,
                state,
                collected["samples"],
                collected["annotation_type"],
                effective_cfg,
                class_id_map,
                spec.task,
                stop_event,
            ),
            daemon=True,
        )
        worker.start()
        return self.get_status(run_id)  # type: ignore[return-value]

    def _update_job(self, run_id: str, **updates: Any) -> None:
        with self._lock:
            if run_id in self._jobs:
                self._jobs[run_id].update(updates)

    def _append_log(self, run_id: str, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        with self._lock:
            job = self._jobs.get(run_id)
            if job is not None:
                job["logs"].append(line)
                if len(job["logs"]) > 200:
                    job["logs"] = job["logs"][-200:]

    def _execute_job(
        self,
        run_id: str,
        state: Any,
        samples: list[dict[str, Any]],
        annotation_type: str,
        config: TrainingConfig,
        class_id_map: dict[str, int],
        task: str,
        stop_event: threading.Event,
    ) -> None:
        self._update_job(run_id, status="running", stage="preparing_data")
        tracker: MLflowTracker | None = None
        mlflow_active = False

        try:
            torch.manual_seed(config.seed)
            n_total = len(samples)
            if n_total == 1:
                train_samples = samples
                val_samples = samples
            else:
                gen = torch.Generator().manual_seed(config.seed)
                perm = torch.randperm(n_total, generator=gen).tolist()
                n_val = max(1, min(n_total - 1, int(round(n_total * config.val_split))))
                val_idx = set(perm[:n_val])
                train_samples = [s for i, s in enumerate(samples) if i not in val_idx]
                val_samples = [s for i, s in enumerate(samples) if i in val_idx]

            self._append_log(
                run_id,
                f"Prepared dataset split: {len(train_samples)} train / {len(val_samples)} val "
                f"(classes={config.preprocess.classes_to_train}, device={config.device})",
            )

            train_ds = FolderTrainingDataset(
                train_samples, state.source, annotation_type, config.preprocess, class_id_map
            )
            val_ds = FolderTrainingDataset(
                val_samples, state.source, annotation_type, config.preprocess, class_id_map
            )
            collate = _detection_collate if task == "detection" else None
            train_loader = DataLoader(
                train_ds,
                batch_size=min(config.batch_size, len(train_ds)),
                shuffle=True,
                num_workers=0,
                collate_fn=collate,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=min(config.batch_size, len(val_ds)),
                shuffle=False,
                num_workers=0,
                collate_fn=collate,
            )

            self._update_job(run_id, stage="building_model", total_steps=len(train_loader))
            self._append_log(
                run_id,
                f"Building {config.model_name} (num_classes={config.num_classes}, pretrained={config.pretrained})...",
            )
            model = build_model(
                config.model_name,
                num_classes=config.num_classes,
                pretrained=config.pretrained,
            ).to(config.device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
            ckpt_mgr = CheckpointManager(config.checkpoint_dir)
            self._append_log(run_id, "Model initialized on " + config.device)

            try:
                tracker = MLflowTracker(experiment_name=config.experiment_name)
                ml_run = tracker.start_run(config)
                mlflow_active = True
                self._update_job(run_id, mlflow_run_id=ml_run.info.run_id)
                self._append_log(run_id, f"MLflow run started: {ml_run.info.run_id[:12]}")
            except Exception as ml_err:
                self._update_job(run_id, mlflow_warning=str(ml_err))
                self._append_log(run_id, f"MLflow unavailable (continuing locally): {ml_err}")

            best_metric: float | None = None
            last_ckpt_path: Path | None = None

            for epoch in range(1, config.epochs + 1):
                if stop_event.is_set():
                    self._append_log(run_id, "Training stopped by user.")
                    self._update_job(
                        run_id,
                        status="stopped",
                        stage="stopped",
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )
                    return

                self._update_job(
                    run_id,
                    stage=f"training (epoch {epoch}/{config.epochs})",
                    current_step=0,
                    total_steps=len(train_loader),
                )
                self._append_log(
                    run_id,
                    f"Epoch {epoch}/{config.epochs} started ({len(train_loader)} batches)...",
                )

                def _on_batch(step: int, total: int, batch_loss: float, ep: int = epoch) -> None:
                    self._update_job(
                        run_id,
                        current_step=step,
                        total_steps=total,
                        train_loss=round(batch_loss, 6),
                    )
                    self._append_log(
                        run_id,
                        f"Epoch {ep}/{config.epochs} | Batch {step}/{total} | loss={batch_loss:.4f}",
                    )

                train_loss = train_one_epoch(
                    model, train_loader, optimizer, config, task, stop_event, on_batch=_on_batch
                )
                if stop_event.is_set():
                    self._append_log(run_id, "Training stopped by user.")
                    self._update_job(
                        run_id,
                        status="stopped",
                        stage="stopped",
                        finished_at=datetime.now(timezone.utc).isoformat(),
                    )
                    return

                self._update_job(run_id, stage=f"validating (epoch {epoch}/{config.epochs})")
                self._append_log(run_id, f"Epoch {epoch}/{config.epochs} validating...")
                val_metrics, primary_key = evaluate(model, val_loader, config, task)
                primary_val = float(val_metrics[primary_key])
                is_best = best_metric is None or primary_val >= best_metric
                if is_best:
                    best_metric = primary_val

                epoch_metrics = {"train_loss": train_loss, **val_metrics}
                ckpt_path = ckpt_mgr.save(
                    run_id=run_id,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    metrics=epoch_metrics,
                    is_best=is_best,
                )
                last_ckpt_path = ckpt_path

                if mlflow_active and tracker is not None:
                    try:
                        tracker.log_metrics(epoch_metrics, step=epoch)
                        if is_best:
                            tracker.log_checkpoint(ckpt_path.parent / "best.pt")
                    except Exception as ml_err:
                        self._update_job(run_id, mlflow_warning=str(ml_err))

                metric_summary = " | ".join(
                    f"{k}={v:.4f}" for k, v in epoch_metrics.items()
                )
                self._append_log(
                    run_id,
                    f"Epoch {epoch}/{config.epochs} complete: {metric_summary}"
                    + (" [best]" if is_best else ""),
                )

                epoch_record = {"epoch": epoch, **epoch_metrics}
                with self._lock:
                    job = self._jobs[run_id]
                    job["current_epoch"] = epoch
                    job["train_loss"] = train_loss
                    job["val_loss"] = val_metrics.get("val_loss")
                    job["primary_metric_name"] = primary_key
                    job["primary_metric_value"] = primary_val
                    job["best_metric"] = best_metric
                    job["checkpoint_path"] = str(last_ckpt_path)
                    job["history"].append(epoch_record)

            self._append_log(run_id, f"Training completed. Checkpoint saved at {last_ckpt_path}")
            self._update_job(
                run_id,
                status="completed",
                stage="completed",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
        except Exception as exc:
            self._append_log(run_id, f"ERROR: {exc}")
            self._update_job(
                run_id,
                status="failed",
                stage="failed",
                error=str(exc),
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
        finally:
            if mlflow_active and tracker is not None:
                try:
                    tracker.end_run()
                except Exception:
                    pass

    def get_status(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(run_id)
            return copy.deepcopy(job) if job is not None else None

    def stop_job(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(run_id)
            if job is None:
                return None
            ev = self._stop_events.get(run_id)
            if ev is not None:
                ev.set()
            job["stage"] = "stopping..."
            if job["status"] == "queued":
                job["status"] = "stopped"
                job["stage"] = "stopped"
                job["finished_at"] = datetime.now(timezone.utc).isoformat()
        self._append_log(run_id, "Stop requested — finishing current batch...")
        return self.get_status(run_id)

    def get_active_job(self) -> dict[str, Any] | None:
        with self._lock:
            for job in self._jobs.values():
                if job["status"] in ("queued", "running"):
                    return copy.deepcopy(job)
        return None

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = [copy.deepcopy(j) for j in self._jobs.values()]
        jobs.sort(key=lambda j: j.get("started_at", ""), reverse=True)
        return jobs
