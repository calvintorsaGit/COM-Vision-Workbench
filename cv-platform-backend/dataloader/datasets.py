"""Step 2: PyTorch datasets built from an inventory + a Source.

Every dataset reads file *bytes* through the ``Source``, so the same code works
for a local folder, a mapped SMB drive, or the TrueNAS API.

    from dataloader.datasets import Inventory, auto_datasets
    inv = Inventory.load("inventory/inventory.json")
    sets = auto_datasets(inv)          # {"classification": ImageFolderDataset, ...}
"""

from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .sources import Source, make_source


# --------------------------------------------------------------------- inventory
class Inventory:
    def __init__(self, data: dict) -> None:
        self.data = data
        self.files: list[dict] = data["files"]

    @classmethod
    def load(cls, path: str | Path = "inventory/inventory.json") -> "Inventory":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def source(self) -> Source:
        return make_source(self.data["source"])

    def select(self, prefix: str = "", kind: str | None = None, ext: str | None = None) -> list[dict]:
        prefix = prefix.strip("/")
        return [
            f for f in self.files
            if (not prefix or f["rel"] == prefix or f["rel"].startswith(prefix + "/"))
            and (kind is None or f["kind"] == kind)
            and (ext is None or f["ext"] == ext)
        ]

    def top_folders(self) -> list[str]:
        return sorted({f["rel"].split("/")[0] for f in self.files if "/" in f["rel"]})


# ----------------------------------------------------------------------- decoders
def decode_image(data: bytes) -> torch.Tensor:
    """Bytes -> float tensor [C, H, W] in [0, 1]."""
    with Image.open(io.BytesIO(data)) as im:
        arr = np.asarray(im, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    else:
        arr = arr.transpose(2, 0, 1)
    scale = 65535.0 if arr.max() > 255 else 255.0
    return torch.from_numpy(arr / scale)


def decode_npy(data: bytes) -> torch.Tensor:
    return torch.from_numpy(np.load(io.BytesIO(data), allow_pickle=False))


def decode_csv(data: bytes) -> tuple[list[str], np.ndarray]:
    rows = list(csv.reader(io.StringIO(data.decode("utf-8"))))
    return rows[0], np.asarray(rows[1:], dtype=np.float32)


# ----------------------------------------------------------------------- datasets
class ImageFolderDataset(Dataset):
    """``<subdir>/<class_name>/*.png`` -> (image, class_index)."""

    def __init__(self, inv: Inventory, subdir: str, source: Source | None = None,
                 transform: Callable | None = None) -> None:
        self.source = source or inv.source()
        self.transform = transform
        depth = len(PurePosixPath(subdir).parts)
        self.items = [f for f in inv.select(subdir, kind="image")
                      if len(PurePosixPath(f["rel"]).parts) == depth + 2]
        self.classes = sorted({PurePosixPath(f["rel"]).parts[depth] for f in self.items})
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.labels = [self.class_to_idx[PurePosixPath(f["rel"]).parts[depth]] for f in self.items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        x = decode_image(self.source.read_bytes(self.items[i]["path"]))
        if self.transform:
            x = self.transform(x)
        return x, self.labels[i]


class PairedAnnotationDataset(Dataset):
    """Images paired with same-stem JSON annotations (e.g. bounding boxes).

    Returns ``(image, target)`` where target = {"boxes": [N,4] xywh, "labels": [N]}.
    Use ``collate_fn=detection_collate`` in the DataLoader (variable N per image).
    """

    def __init__(self, inv: Inventory, subdir: str, source: Source | None = None,
                 label_map: dict[str, int] | None = None) -> None:
        self.source = source or inv.source()
        anns = {PurePosixPath(f["name"]).stem: f for f in inv.select(subdir, ext=".json")}
        imgs = inv.select(subdir, kind="image")
        self.items = [(im, anns[PurePosixPath(im["name"]).stem])
                      for im in imgs if PurePosixPath(im["name"]).stem in anns]
        self.label_map = label_map or {}

    def __len__(self) -> int:
        return len(self.items)

    def _label(self, name: str) -> int:
        return self.label_map.setdefault(name, len(self.label_map))

    def __getitem__(self, i: int):
        im, ann = self.items[i]
        x = decode_image(self.source.read_bytes(im["path"]))
        meta = json.loads(self.source.read_bytes(ann["path"]))
        objs = meta.get("objects", [])
        boxes = torch.tensor([o["bbox"] for o in objs], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([self._label(o["label"]) for o in objs], dtype=torch.int64)
        return x, {"boxes": boxes, "labels": labels}


def detection_collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


class TabularWindowDataset(Dataset):
    """Sliding windows over every CSV in ``subdir`` (time-series telemetry).

    Returns ``(x[window, n_features], y)`` where y = max(target) in the window.
    """

    def __init__(self, inv: Inventory, subdir: str, source: Source | None = None,
                 target_col: str | None = None, window: int = 64, stride: int = 32,
                 drop_cols: tuple[str, ...] = ("t", "time", "timestamp")) -> None:
        source = source or inv.source()
        self.windows: list[tuple[np.ndarray, float]] = []
        self.feature_names: list[str] = []
        for f in inv.select(subdir, kind="table", ext=".csv"):
            header, arr = decode_csv(source.read_bytes(f["path"]))
            tgt = header.index(target_col) if target_col in header else None
            feat_idx = [k for k, h in enumerate(header) if h not in drop_cols and k != tgt]
            self.feature_names = [header[k] for k in feat_idx]
            for s in range(0, len(arr) - window + 1, stride):
                chunk = arr[s : s + window]
                y = float(chunk[:, tgt].max()) if tgt is not None else 0.0
                self.windows.append((chunk[:, feat_idx], y))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int):
        x, y = self.windows[i]
        return torch.from_numpy(x), torch.tensor(y)


class ArrayDataset(Dataset):
    """``*.npy`` samples + optional sidecar CSV (``file,<label_col>,...``)."""

    def __init__(self, inv: Inventory, subdir: str, source: Source | None = None,
                 label_file: str = "labels.csv", label_col: str = "label") -> None:
        self.source = source or inv.source()
        self.items = inv.select(subdir, ext=".npy")
        self.labels: dict[str, float] = {}
        sidecar = [f for f in inv.select(subdir, ext=".csv") if f["name"] == label_file]
        if sidecar:
            text = self.source.read_bytes(sidecar[0]["path"]).decode("utf-8")
            for row in csv.DictReader(io.StringIO(text)):
                if label_col in row:
                    self.labels[row.get("file", "")] = float(row[label_col])


    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        f = self.items[i]
        x = decode_npy(self.source.read_bytes(f["path"]))
        return x, torch.tensor(self.labels.get(f["name"], -1.0))


class SegmentationDataset(Dataset):
    """Paired Image + Mask dataset.

    Returns ``(image[C, H, W], mask[1, H, W])`` tensors.
    """

    def __init__(self, inv: Inventory, subdir: str, source: Source | None = None,
                 transform: Callable | None = None) -> None:
        self.source = source or inv.source()
        self.transform = transform
        files = inv.select(subdir, kind="image")
        
        # Group by relative path stripped of mask/image folder identifiers
        images = {}
        masks = {}
        for f in files:
            rel = f["rel"]
            parts = list(PurePosixPath(rel).parts)
            norm_parts = []
            is_mask = False
            for p in parts:
                p_lower = p.lower()
                if "mask" in p_lower:
                    is_mask = True
                elif p_lower in ("images", "image"):
                    pass
                else:
                    norm_parts.append(p)
            norm_key = "/".join(norm_parts)
            if is_mask:
                masks[norm_key] = f
            else:
                images[norm_key] = f

        # Match images with masks
        common = sorted(set(images.keys()) & set(masks.keys()))
        if common:
            self.items = [(images[k], masks[k]) for k in common]
            self.unpaired_images = [images[k] for k in images if k not in masks]
        else:
            # Fallback to pairing by filename stem if folder names differ
            img_by_stem = {PurePosixPath(f["name"]).stem: f for f in images.values()}
            mask_by_stem = {PurePosixPath(f["name"]).stem: f for f in masks.values()}
            common_stems = sorted(set(img_by_stem.keys()) & set(mask_by_stem.keys()))
            if common_stems:
                self.items = [(img_by_stem[s], mask_by_stem[s]) for s in common_stems]
                self.unpaired_images = [img_by_stem[s] for s in img_by_stem if s not in mask_by_stem]
            else:
                self.items = [(f, None) for f in files]
                self.unpaired_images = [f for f in files]

        self.has_groundtruth = any(m is not None for _, m in self.items)
        self.num_paired = sum(1 for _, m in self.items if m is not None)
        self.total_images = len(images) if images else len(files)
        self.pairing_rate = (self.num_paired / self.total_images) if self.total_images else 0.0
        self.task_type = "segmentation" if self.has_groundtruth else "unlabeled_vision"

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        im_file, mask_file = self.items[i]
        img = decode_image(self.source.read_bytes(im_file["path"]))
        if mask_file is not None:
            mask = decode_image(self.source.read_bytes(mask_file["path"]))
        else:
            mask = torch.zeros((1, img.shape[1], img.shape[2]), dtype=torch.float32)
        if self.transform:
            img = self.transform(img)
        return img, mask


# ----------------------------------------------------------------- auto detection
def detect_layout(inv: Inventory, folder: str) -> str:
    """Guess which dataset class fits a folder."""
    files = inv.select(folder)
    kinds = defaultdict(int)
    for f in files:
        kinds[f["kind"]] += 1

    img_stems = {PurePosixPath(f["name"]).stem for f in files if f["kind"] == "image"}
    json_stems = {PurePosixPath(f["name"]).stem for f in files if f["ext"] == ".json"}
    
    # Check for segmentation (both image and mask files present)
    has_masks = any("mask" in f["path"].lower() for f in files if f["kind"] == "image")
    has_images = any("image" in f["path"].lower() or "frame" in f["path"].lower() for f in files if f["kind"] == "image")
    if has_masks and has_images:
        return "segmentation"

    if img_stems and len(img_stems & json_stems) >= 0.5 * len(img_stems):
        return "paired_annotation"
    if kinds["image"] and all(len(PurePosixPath(f["rel"]).parts) == 3
                              for f in files if f["kind"] == "image"):
        return "image_folder"
    if any(f["ext"] == ".npy" for f in files):
        return "array"
    if kinds["table"]:
        return "tabular"
    return "unknown"


def auto_datasets(inv: Inventory, source: Source | None = None, **tabular_kw) -> dict[str, Dataset]:
    source = source or inv.source()
    out: dict[str, Dataset] = {}

    # 1. First check if the root itself is a paired segmentation dataset
    if detect_layout(inv, "") == "segmentation":
        ds = SegmentationDataset(inv, "", source)
        if len(ds) > 0:
            name = PurePosixPath(inv.data["root"]).name or "segmentation"
            out[name] = ds
            return out

    # 2. Otherwise check top folders
    folders = inv.top_folders() or ["."]
    for folder in folders:
        layout = detect_layout(inv, folder)
        if layout == "segmentation":
            ds = SegmentationDataset(inv, folder, source)
            if len(ds) > 0:
                out[folder] = ds
        elif layout == "image_folder":
            ds = ImageFolderDataset(inv, folder, source)
            if len(ds) > 0:
                out[folder] = ds
        elif layout == "paired_annotation":
            ds = PairedAnnotationDataset(inv, folder, source)
            if len(ds) > 0:
                out[folder] = ds
        elif layout == "array":
            ds = ArrayDataset(inv, folder, source)
            if len(ds) > 0:
                out[folder] = ds
        elif layout == "tabular":
            ds = TabularWindowDataset(inv, folder, source, **tabular_kw)
            if len(ds) > 0:
                out[folder] = ds
        else:
            print(f"[skip] {folder}: no loader for this layout yet")
    return out

