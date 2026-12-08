"""Model-aware preprocessing for DeepLabV3, SegFormer, and Faster R-CNN."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ModelName = Literal["deeplabv3", "segformer", "faster_rcnn"]
TensorDType = Literal["float32", "float16", "bfloat16"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class PreprocessConfig:
    """Preprocessing configuration shared between Dataloader/Viewer and Training."""

    model_name: ModelName = "deeplabv3"
    image_size: tuple[int, int] = (512, 512)  # (height, width)
    tensor_dtype: TensorDType = "float32"
    classes_to_train: list[str] = field(default_factory=list)
    normalize: bool = True

    def torch_dtype(self) -> torch.dtype:
        if self.tensor_dtype not in _DTYPE_MAP:
            raise ValueError(f"Unsupported tensor_dtype: {self.tensor_dtype}")
        return _DTYPE_MAP[self.tensor_dtype]


def _mask_to_boxes_and_labels(
    mask: torch.Tensor,
    class_ids: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Extract per-class bounding boxes [N, 4] (xyxy) and labels [N] from a 2D mask."""
    unique_ids = [int(c) for c in torch.unique(mask).tolist() if int(c) > 0]
    if class_ids is not None:
        allowed = set(class_ids)
        unique_ids = [c for c in unique_ids if c in allowed]

    boxes: list[list[float]] = []
    labels: list[int] = []
    for cid in unique_ids:
        ys, xs = torch.where(mask == cid)
        if ys.numel() == 0:
            continue
        x1, y1 = float(xs.min().item()), float(ys.min().item())
        x2, y2 = float(xs.max().item()) + 1.0, float(ys.max().item()) + 1.0
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            labels.append(cid)

    if not boxes:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


def preprocess_sample(
    image: Image.Image | torch.Tensor,
    target: Image.Image | torch.Tensor | dict[str, Any] | None,
    config: PreprocessConfig,
    class_id_map: dict[str, int] | None = None,
) -> tuple[torch.Tensor, Any]:
    """Resize, cast, filter classes, and format (image, target) for the selected model."""
    h, w = config.image_size

    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        img_t = torch.from_numpy(arr).permute(2, 0, 1)  # [3, H, W]
    else:
        img_t = image.float()
        if img_t.ndim == 2:
            img_t = img_t.unsqueeze(0)
        if img_t.shape[0] == 1:
            img_t = img_t.repeat(3, 1, 1)
        orig_h, orig_w = int(img_t.shape[-2]), int(img_t.shape[-1])

    img_t = F.interpolate(
        img_t.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False
    ).squeeze(0)

    if config.normalize:
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
        img_t = (img_t - mean) / std

    img_t = img_t.to(dtype=config.torch_dtype())

    if target is None:
        return img_t, None

    selected_ids: list[int] | None = None
    if config.classes_to_train and class_id_map:
        selected_ids = [class_id_map[c] for c in config.classes_to_train if c in class_id_map]

    # Case 1: Detection dict target (boxes + labels)
    if isinstance(target, dict) and "boxes" in target:
        boxes = target["boxes"].clone().float()
        labels = target["labels"].clone().long()
        if boxes.numel() > 0:
            scale_x = w / max(orig_w, 1)
            scale_y = h / max(orig_h, 1)
            boxes[:, [0, 2]] *= scale_x
            boxes[:, [1, 3]] *= scale_y
        if selected_ids is not None and labels.numel() > 0:
            keep = torch.isin(labels, torch.tensor(selected_ids, dtype=labels.dtype))
            boxes = boxes[keep]
            labels = labels[keep]
        return img_t, {"boxes": boxes, "labels": labels}

    # Case 2: Mask target (PIL Image or Tensor)
    if isinstance(target, Image.Image):
        mask_arr = np.asarray(target.convert("L"), dtype=np.int64)
        mask_t = torch.from_numpy(mask_arr)
    else:
        mask_t = target.long()
        if mask_t.ndim == 3:
            mask_t = mask_t.squeeze(0)

    mask_t = (
        F.interpolate(
            mask_t.unsqueeze(0).unsqueeze(0).float(), size=(h, w), mode="nearest"
        )
        .squeeze(0)
        .squeeze(0)
        .long()
    )

    if selected_ids is not None:
        keep_mask = torch.zeros_like(mask_t, dtype=torch.bool)
        for cid in selected_ids:
            keep_mask |= mask_t == cid
        mask_t = torch.where(keep_mask, mask_t, torch.zeros_like(mask_t))

    if config.model_name == "faster_rcnn":
        return img_t, _mask_to_boxes_and_labels(mask_t, selected_ids)

    return img_t, mask_t
