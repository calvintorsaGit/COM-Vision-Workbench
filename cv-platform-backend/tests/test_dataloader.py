"""Offline smoke tests for dataloader without UI or network dependencies."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataloader.explore import build_inventory
from dataloader.datasets import (
    Inventory,
    auto_datasets,
    PairedAnnotationDataset,
    detection_collate,
    decode_image,
    decode_npy,
    decode_csv,
)
from dataloader.synthetic import (
    make_classification,
    make_detection,
    make_telemetry,
    make_spectra,
)


class TestDataloaderDecoders(unittest.TestCase):
    def test_decode_image(self):
        # Create a synthetic 1-channel PNG in memory
        from PIL import Image
        import io

        im = Image.fromarray((np.ones((16, 16)) * 128).astype(np.uint8))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        tensor = decode_image(buf.getvalue())
        self.assertEqual(tensor.ndim, 3)  # [C, H, W]
        self.assertEqual(tensor.shape, (1, 16, 16))
        self.assertTrue(0.0 <= tensor.min() and tensor.max() <= 1.0)

    def test_decode_npy(self):
        import io

        arr = np.arange(10, dtype=np.float32)
        buf = io.BytesIO()
        np.save(buf, arr)
        tensor = decode_npy(buf.getvalue())
        self.assertEqual(tuple(tensor.shape), (10,))

    def test_decode_csv(self):
        csv_bytes = b"t,sensor_a,sensor_b\n0,1.5,2.5\n1,3.0,4.0\n"
        headers, data = decode_csv(csv_bytes)
        self.assertEqual(headers, ["t", "sensor_a", "sensor_b"])
        self.assertEqual(data.shape, (2, 3))


class TestDataloaderPipeline(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        rng = np.random.default_rng(123)

        # Generate minimal data for each modality
        make_classification(self.root, rng, n_per_class=3, size=32)
        make_detection(self.root, rng, n=3, size=128)
        make_telemetry(self.root, rng, n_files=2, rows=300)  # rows must be > 200 for start offset
        make_spectra(self.root, rng, n=6, length=64)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_inventory_and_auto_datasets(self):
        # 1. Build inventory
        inv_dict = build_inventory(str(self.root), max_depth=None, tree=False)
        self.assertGreater(inv_dict["num_files"], 0)
        self.assertIn("files", inv_dict)

        # 2. Wrap in Inventory helper
        inv = Inventory(inv_dict)
        self.assertEqual(len(inv.files), inv_dict["num_files"])

        # 3. Auto-detect datasets
        datasets = auto_datasets(inv, target_col="anomaly", window=32, stride=16)
        self.assertIn("classification", datasets)
        self.assertIn("detection", datasets)
        self.assertIn("telemetry", datasets)
        self.assertIn("spectra", datasets)

        # 4. Draw batches from DataLoader for each dataset
        batch_size = 2
        for name, ds in datasets.items():
            self.assertGreater(len(ds), 0, f"Dataset {name} should not be empty")
            collate = detection_collate if isinstance(ds, PairedAnnotationDataset) else None
            loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate)

            batch_x, batch_y = next(iter(loader))
            self.assertIsNotNone(batch_x, f"{name}: batch_x is None")
            self.assertIsNotNone(batch_y, f"{name}: batch_y is None")

            # Check batch size dimension
            self.assertEqual(len(batch_x), batch_size, f"{name}: x batch size mismatch")
            if isinstance(batch_y, list):
                self.assertEqual(len(batch_y), batch_size, f"{name}: y batch size mismatch")
            else:
                self.assertEqual(len(batch_y), batch_size, f"{name}: y batch size mismatch")


if __name__ == "__main__":
    unittest.main()

