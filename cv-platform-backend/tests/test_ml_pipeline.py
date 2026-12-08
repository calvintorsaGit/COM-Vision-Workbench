"""Offline unit tests for preprocessing, model registry, and checkpointing."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.models import build_model, get_model_spec
from ml.preprocessing import PreprocessConfig, preprocess_sample
from ml.trainer import CheckpointManager


class TestPreprocessing(unittest.TestCase):
    def _make_sample(self, size=(64, 64)):
        img = Image.fromarray(np.full((*size, 3), 120, dtype=np.uint8))
        mask_arr = np.zeros(size, dtype=np.uint8)
        mask_arr[10:30, 10:30] = 1
        mask_arr[35:55, 35:55] = 2
        mask = Image.fromarray(mask_arr)
        return img, mask

    def test_segmentation_preprocess_deeplab_and_segformer(self):
        img, mask = self._make_sample((64, 64))
        for model_name in ("deeplabv3", "segformer"):
            cfg = PreprocessConfig(
                model_name=model_name,
                image_size=(32, 48),
                tensor_dtype="float32",
                classes_to_train=["rock"],
            )
            x, y = preprocess_sample(img, mask, cfg, class_id_map={"rock": 1, "crater": 2})
            self.assertEqual(tuple(x.shape), (3, 32, 48))
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(tuple(y.shape), (32, 48))
            self.assertEqual(y.dtype, torch.int64)
            # Class 2 ("crater") should be filtered out
            self.assertNotIn(2, torch.unique(y).tolist())
            self.assertIn(1, torch.unique(y).tolist())

    def test_detection_preprocess_faster_rcnn(self):
        img, mask = self._make_sample((64, 64))
        cfg = PreprocessConfig(
            model_name="faster_rcnn",
            image_size=(128, 128),
            tensor_dtype="float16",
        )
        x, target = preprocess_sample(img, mask, cfg)
        self.assertEqual(tuple(x.shape), (3, 128, 128))
        self.assertEqual(x.dtype, torch.float16)
        self.assertIn("boxes", target)
        self.assertIn("labels", target)
        self.assertEqual(tuple(target["boxes"].shape), (2, 4))
        self.assertEqual(target["labels"].tolist(), [1, 2])


class TestModelsAndCheckpoints(unittest.TestCase):
    def test_model_specs(self):
        self.assertEqual(get_model_spec("deeplabv3").task, "segmentation")
        self.assertEqual(get_model_spec("segformer").task, "segmentation")
        self.assertEqual(get_model_spec("faster_rcnn").task, "detection")

    def test_build_deeplab_and_checkpoint(self):
        model = build_model("deeplabv3", num_classes=3, pretrained=False)
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(tmp)
            ckpt = mgr.save("run-001", epoch=1, model=model, metrics={"val_loss": 0.42}, is_best=True)
            self.assertTrue(ckpt.exists())
            self.assertTrue((Path(tmp) / "run-001" / "best.pt").exists())


if __name__ == "__main__":
    unittest.main()
