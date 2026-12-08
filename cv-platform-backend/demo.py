"""End-to-end demo: inventory -> auto-detected datasets -> one batch from each.

    python demo.py                              # uses inventory/inventory.json
    python demo.py --inventory path/to/inventory.json
"""

import argparse

from torch.utils.data import DataLoader

from dataloader.datasets import (Inventory, PairedAnnotationDataset, TabularWindowDataset,
                                 auto_datasets, detection_collate)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default="inventory/inventory.json")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    inv = Inventory.load(args.inventory)
    print(f"Inventory: {inv.data['source']}  ({len(inv.files)} files)\n")

    for name, ds in auto_datasets(inv, target_col="anomaly").items():
        collate = detection_collate if isinstance(ds, PairedAnnotationDataset) else None
        # num_workers=0: the TrueNAS websocket can't be pickled into worker processes.
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=0, collate_fn=collate)
        x, y = next(iter(loader))
        gt_status = "YES (Supervised)" if getattr(ds, "has_groundtruth", True) else "NO (Unsupervised / Inference)"
        if hasattr(ds, "num_paired"):
            gt_status += f" [{ds.num_paired}/{ds.total_images} paired - {int(ds.pairing_rate * 100)}%]"
        print(f"[{name}] {type(ds).__name__}: {len(ds)} samples | Ground Truth: {gt_status}")
        print(f"    x: {tuple(x.shape)} {x.dtype}")
        if isinstance(y, list):
            print(f"    y: {len(y)} targets, first has {len(y[0]['boxes'])} boxes")
        elif y.ndim > 1:
            print(f"    y (mask): {tuple(y.shape)} {y.dtype}")
        else:
            print(f"    y: {tuple(y.shape)} -> {y[:8].tolist()}")
        if hasattr(ds, "classes"):
            print(f"    classes: {ds.classes}")
        if isinstance(ds, TabularWindowDataset):
            print(f"    features: {ds.feature_names}")
        print()


if __name__ == "__main__":
    main()
