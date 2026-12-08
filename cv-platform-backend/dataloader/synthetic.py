"""Generate a small mixed synthetic dataset that mimics what a NAS folder may hold.

    python -m dataloader.synthetic --out synthetic_data

Layout produced (space-flavoured so it resembles real mission data):

    synthetic_data/
      classification/<class>/img_XXXX.png     ImageFolder-style (star/galaxy/debris)
      detection/images/frame_XXXX.png         images ...
      detection/annotations/frame_XXXX.json   ... + same-stem JSON bounding boxes
      telemetry/pass_XXX.csv                  time-series sensor CSVs
      spectra/spec_XXXX.npy + labels.csv      1-D arrays with a sidecar label table
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["star", "galaxy", "debris"]


def _noise_bg(rng, size):
    return rng.normal(8, 4, (size, size)).clip(0, 255)


def _star(rng, size):
    img = _noise_bg(rng, size)
    yy, xx = np.mgrid[:size, :size]
    cy, cx = rng.uniform(size * 0.3, size * 0.7, 2)
    s = rng.uniform(1.0, 2.5)
    img += 240 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s**2))
    return img


def _galaxy(rng, size):
    img = _noise_bg(rng, size)
    yy, xx = np.mgrid[:size, :size]
    cy, cx = rng.uniform(size * 0.35, size * 0.65, 2)
    a, b = rng.uniform(6, 12), rng.uniform(2, 5)
    t = rng.uniform(0, np.pi)
    xr = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
    yr = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
    img += 160 * np.exp(-(xr**2 / (2 * a**2) + yr**2 / (2 * b**2)))
    return img


def _debris(rng, size):
    img = _noise_bg(rng, size)
    x0, y0 = rng.uniform(0, size, 2)
    ang = rng.uniform(0, np.pi)
    for t in np.linspace(-size / 3, size / 3, 200):
        x, y = int(x0 + t * np.cos(ang)), int(y0 + t * np.sin(ang))
        if 0 <= x < size and 0 <= y < size:
            img[y, x] = 200
    return img


def _to_png(arr, path):
    Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(path)


def make_classification(root: Path, rng, n_per_class: int, size: int = 64):
    for cls, fn in zip(CLASSES, (_star, _galaxy, _debris)):
        d = root / "classification" / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            _to_png(fn(rng, size), d / f"img_{i:04d}.png")


def make_detection(root: Path, rng, n: int, size: int = 128):
    (root / "detection/images").mkdir(parents=True, exist_ok=True)
    (root / "detection/annotations").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = _noise_bg(rng, size)
        boxes = []
        for _ in range(rng.integers(1, 5)):
            cls = int(rng.integers(0, 2))  # 0=star, 1=galaxy
            patch = (_star if cls == 0 else _galaxy)(rng, 32) - 8
            y, x = rng.integers(0, size - 32, 2)
            img[y : y + 32, x : x + 32] += patch
            boxes.append({"bbox": [int(x), int(y), 32, 32], "label": CLASSES[cls]})
        _to_png(img, root / f"detection/images/frame_{i:04d}.png")
        (root / f"detection/annotations/frame_{i:04d}.json").write_text(
            json.dumps({"image": f"frame_{i:04d}.png", "objects": boxes}, indent=1)
        )


def make_telemetry(root: Path, rng, n_files: int, rows: int = 600):
    d = root / "telemetry"
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n_files):
        t = np.arange(rows)
        anomaly = np.zeros(rows, dtype=int)
        start = rng.integers(100, rows - 100)
        anomaly[start : start + rng.integers(10, 40)] = 1 if rng.random() < 0.6 else 0
        temp = 20 + 5 * np.sin(2 * np.pi * t / 95) + rng.normal(0, 0.3, rows) + 8 * anomaly
        volt = 28 + rng.normal(0, 0.05, rows) - 1.5 * anomaly
        gyro = rng.normal(0, 0.01, (rows, 3))
        with open(d / f"pass_{i:03d}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "temp_c", "bus_v", "gyro_x", "gyro_y", "gyro_z", "anomaly"])
            for k in range(rows):
                w.writerow([k, f"{temp[k]:.3f}", f"{volt[k]:.3f}", *(f"{g:.5f}" for g in gyro[k]), anomaly[k]])


def make_spectra(root: Path, rng, n: int, length: int = 256):
    d = root / "spectra"
    d.mkdir(parents=True, exist_ok=True)
    wl = np.linspace(0, 1, length)
    with open(d / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "label", "redshift"])
        for i in range(n):
            label = int(rng.integers(0, 3))
            z = rng.uniform(0, 0.3)
            spec = np.exp(-wl * (label + 1)) + rng.normal(0, 0.02, length)
            for line in (0.3, 0.55, 0.8)[: label + 1]:
                spec += 0.5 * np.exp(-((wl - line * (1 + z)) ** 2) / 1e-4)
            np.save(d / f"spec_{i:04d}.npy", spec.astype(np.float32))
            w.writerow([f"spec_{i:04d}.npy", label, f"{z:.4f}"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synthetic_data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=40, help="samples per class / group")
    args = ap.parse_args()
    root, rng = Path(args.out), np.random.default_rng(args.seed)
    make_classification(root, rng, args.n)
    make_detection(root, rng, args.n)
    make_telemetry(root, rng, max(4, args.n // 5))
    make_spectra(root, rng, args.n * 2)
    print(f"Synthetic data written to {root.resolve()}")


if __name__ == "__main__":
    main()
