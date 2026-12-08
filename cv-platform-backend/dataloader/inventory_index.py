"""Reusable inventory browsing, preview, diagnostics, and folder sample inspection."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import torch
from PIL import Image


def list_files_in_folder(
    state: Any,
    folder: str = "",
    search: str = "",
    mode: str = "folders",
    page: int = 1,
    limit: int = 50,
) -> dict[str, Any]:
    """List immediate subfolders and files under `folder`, matching ViewerHandler._serve_files."""
    folder = folder.strip("/")
    search_q = search.lower()
    page = max(1, int(page))
    limit = max(1, min(100, int(limit)))

    prefix = (folder + "/") if folder else ""
    prefix_len = len(prefix)

    subfolders_map: dict[str, dict[str, Any]] = {}
    direct_files: list[dict[str, Any]] = []
    all_subtree_files: list[dict[str, Any]] = []

    for f in state.files:
        rel = f.get("rel", "")
        if not prefix or rel.startswith(prefix):
            all_subtree_files.append(f)
            remainder = rel[prefix_len:]
            if "/" in remainder:
                child_name = remainder.split("/")[0]
                child_folder = (prefix + child_name).rstrip("/")
                if child_folder not in subfolders_map:
                    subfolders_map[child_folder] = {
                        "folder": child_folder,
                        "name": child_name,
                        "count": 0,
                        "direct_gt": 0,
                        "has_gt": False,
                    }
                subfolders_map[child_folder]["count"] += 1
                file_parent = "/".join(rel.split("/")[:-1])
                if file_parent == child_folder:
                    if ("mask" in f.get("path", "").lower()) or (f.get("ext", "").lower() == ".exr"):
                        subfolders_map[child_folder]["direct_gt"] += 1
            else:
                direct_files.append(f)

    for s in subfolders_map.values():
        s["has_gt"] = s["direct_gt"] > 0

    subfolders = sorted(
        subfolders_map.values(),
        key=lambda x: (0 if x["has_gt"] else 1, -x["count"], x["name"].lower()),
    )

    if search_q:
        matched = [
            f
            for f in all_subtree_files
            if search_q in f.get("name", "").lower() or search_q in f.get("rel", "").lower()
        ]
        total = len(matched)
        start = (page - 1) * limit
        return {
            "subfolders": [],
            "files": matched[start : start + limit],
            "total": total,
            "total_subtree": len(all_subtree_files),
            "page": page,
            "limit": limit,
            "mode": "search",
        }

    if mode == "flat":
        total = len(all_subtree_files)
        start = (page - 1) * limit
        return {
            "subfolders": subfolders,
            "files": all_subtree_files[start : start + limit],
            "total": total,
            "total_subtree": total,
            "page": page,
            "limit": limit,
            "mode": "flat",
        }

    total = len(direct_files)
    start = (page - 1) * limit
    return {
        "subfolders": subfolders,
        "files": direct_files[start : start + limit],
        "total": total,
        "total_subtree": len(all_subtree_files),
        "page": page,
        "limit": limit,
        "mode": "folders",
    }


def get_file_preview(state: Any, file_path: str) -> dict[str, Any]:
    """Return a structured preview payload for CSV/TSV, text/JSON, or binary files."""
    if state.source is None:
        raise RuntimeError(
            f"TrueNAS unreachable: {state.source_error or 'Network timeout'}. Please check VPN."
        )
    raw_bytes = state.source.read_bytes(file_path)
    ext = file_path.lower().rsplit(".", 1)[-1] if "." in file_path else ""

    if ext in ("csv", "tsv"):
        text = raw_bytes.decode("utf-8", errors="replace")
        first_line = text.split("\n")[0] if text else ""
        delim = (
            ";"
            if first_line.count(";") > first_line.count(",")
            else ("," if ext == "csv" else "\t")
        )
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        rows = [[cell.strip() for cell in r if cell != ""] for r in reader if any(r)]
        cols = rows[0] if rows else []
        data_rows = rows[1:51] if len(rows) > 1 else []
        return {"type": "table", "columns": cols, "rows": data_rows}

    if ext in ("json", "txt", "yaml", "yml"):
        text = raw_bytes.decode("utf-8", errors="replace")
        return {"type": "text", "text": text[:10000]}

    return {
        "type": "binary",
        "size": len(raw_bytes),
        "message": f"Preview not available for .{ext} file.",
    }


def get_pair_diagnostics(state: Any, image_path: str, mask_path: str = "") -> dict[str, Any]:
    """Inspect image and optional mask dimensions, channels, and foreground ratio."""
    if state.source is None:
        raise RuntimeError(
            f"TrueNAS unreachable: {state.source_error or 'Network timeout'}. Please check VPN."
        )
    img_bytes = state.source.read_bytes(image_path)
    with Image.open(io.BytesIO(img_bytes)) as im:
        img_w, img_h = im.size
        img_mode = im.mode
        img_bands = len(im.getbands())

    res: dict[str, Any] = {
        "image": {
            "path": image_path,
            "width": img_w,
            "height": img_h,
            "mode": img_mode,
            "channels": img_bands,
            "tensor_shape": [img_bands, img_h, img_w],
        },
        "has_groundtruth": False,
    }

    if mask_path:
        mask_bytes = state.source.read_bytes(mask_path)
        with Image.open(io.BytesIO(mask_bytes)) as m:
            mask_w, mask_h = m.size
            mask_mode = m.mode
            arr = np.asarray(m)
            non_zero = int(np.count_nonzero(arr))
            total_px = arr.size
            fg_pct = round((non_zero / total_px) * 100, 2) if total_px else 0.0
            mask_bands = len(m.getbands())

        res["has_groundtruth"] = True
        res["mask"] = {
            "path": mask_path,
            "width": mask_w,
            "height": mask_h,
            "mode": mask_mode,
            "channels": mask_bands,
            "tensor_shape": [1, mask_h, mask_w],
            "foreground_percent": fg_pct,
            "is_empty": fg_pct == 0.0,
        }
        res["aligned"] = img_w == mask_w and img_h == mask_h
        res["ready_for_training"] = res["aligned"] and not res["mask"]["is_empty"]

    return res


def _strip_role_parts(folder_rel: str) -> str:
    parts = [p for p in folder_rel.replace("\\", "/").split("/") if p]
    cleaned = [p for p in parts if p.lower() not in ("images", "image", "annotations", "labels")]
    return "/".join(cleaned)


def collect_folder_samples(state: Any, folder: str = "") -> dict[str, Any]:
    """Collect paired samples (masks or JSON bounding boxes) and classes inside `folder`."""
    clean_folder = folder.strip("/")
    prefix = (clean_folder + "/") if clean_folder else ""

    folder_files = [
        f
        for f in state.files
        if not prefix or f.get("rel", "") == clean_folder or f.get("rel", "").startswith(prefix)
    ]
    non_mask_images = [
        f
        for f in folder_files
        if f.get("kind") == "image" and not f.get("is_mask") and not f.get("is_exr")
    ]

    # 1. Mask-paired samples (from ViewerState enrichment)
    mask_samples: list[dict[str, Any]] = []
    mask_classes: set[str] = set()
    for img in non_mask_images:
        masks = img.get("masks") or []
        if img.get("has_groundtruth") and masks:
            for m in masks:
                label = (m.get("label") or "Mask").strip() or "Mask"
                mask_classes.add(label)
            mask_samples.append({"image": img, "masks": masks, "json": None})

    if mask_samples:
        total_images = len(non_mask_images)
        paired_images = len(mask_samples)
        return {
            "folder": clean_folder,
            "total_files": len(folder_files),
            "total_images": total_images,
            "paired_images": paired_images,
            "pairing_rate": round(paired_images / total_images, 4) if total_images else 0.0,
            "annotation_type": "masks",
            "suggested_task": "segmentation",
            "classes": sorted(mask_classes),
            "trainable": True,
            "samples": mask_samples,
        }

    # 2. Fallback: JSON bounding-box paired samples
    json_files = [f for f in folder_files if f.get("ext", "").lower() == ".json"]
    json_by_group_stem: dict[tuple[str, str], dict[str, Any]] = {}
    json_by_stem: dict[str, dict[str, Any]] = {}
    for jf in json_files:
        stem = PurePosixPath(jf.get("name", "")).stem
        grp = _strip_role_parts(jf.get("folder", ""))
        json_by_group_stem[(grp, stem)] = jf
        json_by_stem[stem] = jf

    json_samples: list[dict[str, Any]] = []
    for img in non_mask_images:
        stem = PurePosixPath(img.get("name", "")).stem
        grp = _strip_role_parts(img.get("folder", ""))
        matched_json = json_by_group_stem.get((grp, stem)) or json_by_stem.get(stem)
        if matched_json is not None:
            json_samples.append({"image": img, "masks": [], "json": matched_json})

    if json_samples:
        json_classes: set[str] = set()
        valid_samples: list[dict[str, Any]] = []
        if state.source is not None:
            for idx, s in enumerate(json_samples):
                if idx >= 20 and valid_samples:
                    valid_samples.extend(json_samples[idx:])
                    break
                try:
                    meta = json.loads(state.source.read_bytes(s["json"]["path"]).decode("utf-8"))
                except Exception:
                    continue
                if isinstance(meta, dict) and isinstance(meta.get("objects"), list):
                    valid_samples.append(s)
                    for obj in meta["objects"]:
                        if isinstance(obj, dict) and obj.get("label"):
                            json_classes.add(str(obj["label"]))
        else:
            valid_samples = json_samples

        if valid_samples:
            total_images = len(non_mask_images)
            paired_images = len(valid_samples)
            return {
                "folder": clean_folder,
                "total_files": len(folder_files),
                "total_images": total_images,
                "paired_images": paired_images,
                "pairing_rate": round(paired_images / total_images, 4) if total_images else 0.0,
                "annotation_type": "json_boxes",
                "suggested_task": "detection",
                "classes": sorted(json_classes),
                "trainable": True,
                "samples": valid_samples,
            }

    total_images = len(non_mask_images)
    return {
        "folder": clean_folder,
        "total_files": len(folder_files),
        "total_images": total_images,
        "paired_images": 0,
        "pairing_rate": 0.0,
        "annotation_type": "none",
        "suggested_task": "unlabeled",
        "classes": [],
        "trainable": False,
        "samples": [],
    }


def inspect_folder(state: Any, folder: str = "") -> dict[str, Any]:
    """Inspect a dataset directory for paired ground truth and discovered classes."""
    collected = collect_folder_samples(state, folder)
    samples = collected.pop("samples")
    collected["sample_preview_paths"] = [s["image"]["path"] for s in samples[:5]]
    if not collected["trainable"]:
        collected["warning"] = (
            "No paired ground-truth masks or box annotations found in this folder."
        )
    else:
        collected["warning"] = None
    return collected


def load_merged_mask(
    source: Any,
    sample: dict[str, Any],
    class_id_map: dict[str, int],
    image_size_wh: tuple[int, int],
) -> Image.Image:
    """Merge one or more per-class binary masks into a single class-ID mask PIL image."""
    width, height = image_size_wh
    merged = np.zeros((height, width), dtype=np.uint8)

    # Fixed deterministic priority order based on class_id_map assignment
    ordered_masks = sorted(
        sample.get("masks", []),
        key=lambda m: class_id_map.get((m.get("label") or "Mask").strip() or "Mask", 0),
    )

    for m in ordered_masks:
        label = (m.get("label") or "Mask").strip() or "Mask"
        if label not in class_id_map:
            continue
        cid = class_id_map[label]
        raw_bytes = source.read_bytes(m["path"])
        with Image.open(io.BytesIO(raw_bytes)) as mask_im:
            mask_l = mask_im.convert("L")
            if mask_l.size != (width, height):
                mask_l = mask_l.resize((width, height), Image.NEAREST)
            arr = np.asarray(mask_l, dtype=np.uint8)
        merged[arr > 0] = cid

    return Image.fromarray(merged, mode="L")


def load_json_boxes(
    source: Any,
    json_file: dict[str, Any],
    class_id_map: dict[str, int],
) -> dict[str, torch.Tensor]:
    """Load JSON [x, y, w, h] object annotations as xyxy boxes and integer labels."""
    raw = source.read_bytes(json_file["path"]).decode("utf-8")
    meta = json.loads(raw)
    boxes: list[list[float]] = []
    labels: list[int] = []

    for obj in meta.get("objects", []):
        if not isinstance(obj, dict):
            continue
        label_name = str(obj.get("label", ""))
        if label_name not in class_id_map:
            continue
        bbox = obj.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x, y, w, h = [float(v) for v in bbox]
        if w <= 0 or h <= 0:
            continue
        boxes.append([x, y, x + w, y + h])
        labels.append(class_id_map[label_name])

    if not boxes:
        return {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
        }
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }
