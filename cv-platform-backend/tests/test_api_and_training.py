"""API and end-to-end 1-epoch CPU training tests on synthetic datasets."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from fastapi import HTTPException
from PIL import Image

import api.app as api_app
from dataloader.explore import build_inventory
from dataloader.synthetic import make_detection
from dataloader.viewer import ViewerState
from ml.runner import TrainingJobManager


def _make_segmentation_folder(root: Path, count: int = 4, size: int = 64) -> None:
    img_dir = root / "seg_dataset" / "images"
    floor_dir = root / "seg_dataset" / "FinalImageMask_Floor"
    rock_dir = root / "seg_dataset" / "FinalImageMask_Rock"
    img_dir.mkdir(parents=True, exist_ok=True)
    floor_dir.mkdir(parents=True, exist_ok=True)
    rock_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    for idx in range(1, count + 1):
        rgb = rng.integers(20, 220, size=(size, size, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(img_dir / f"frame_{idx:04d}.png")

        floor_mask = np.zeros((size, size), dtype=np.uint8)
        floor_mask[size // 2 :, :] = 255
        Image.fromarray(floor_mask).save(floor_dir / f"frame_{idx:04d}.png")

        rock_mask = np.zeros((size, size), dtype=np.uint8)
        rock_mask[8:24, 8:24] = 255
        Image.fromarray(rock_mask).save(rock_dir / f"frame_{idx:04d}.png")


class TestApiAndTraining(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _make_segmentation_folder(self.root, count=4, size=64)
        make_detection(self.root, np.random.default_rng(42), n=4, size=64)
        (self.root / "empty_folder").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(
            self.root / "empty_folder" / "unlabeled.png"
        )

        inv_dict = build_inventory(str(self.root), max_depth=None, tree=False)
        inv_path = self.root / "inventory.json"
        inv_path.write_text(json.dumps(inv_dict), encoding="utf-8")

        self._old_mlflow_uri = os.environ.get("MLFLOW_TRACKING_URI")
        os.environ["MLFLOW_TRACKING_URI"] = (self.root / "mlruns").resolve().as_uri()

        api_app.JOB_MANAGER = TrainingJobManager()
        api_app.set_state(ViewerState(str(inv_path)))

    def tearDown(self) -> None:
        api_app.set_state(None)
        if self._old_mlflow_uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = self._old_mlflow_uri
        self._tmp.cleanup()

    def _poll_until_done(self, run_id: str, timeout_s: float = 60.0) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            data = api_app.api_train_status(run_id)
            if data["status"] in ("completed", "failed", "stopped"):
                return data
            time.sleep(0.15)
        self.fail(f"Run {run_id} did not finish within {timeout_s}s")

    def test_openapi_routes_registered(self) -> None:
        schema = api_app.app.openapi()
        paths = set(schema["paths"].keys())
        expected = {
            "/health",
            "/api/summary",
            "/api/inventory",
            "/api/files",
            "/api/raw",
            "/api/preview",
            "/api/diagnostics",
            "/api/dataset/inspect",
            "/api/models",
            "/api/preprocess/validate",
            "/api/preprocess/preview",
            "/api/train/start",
            "/api/train/active",
            "/api/train/{run_id}/status",
            "/api/train/{run_id}/stop",
            "/api/results/runs",
        }
        self.assertTrue(expected.issubset(paths), f"Missing routes: {expected - paths}")

    def test_viewer_and_inspection_endpoints(self) -> None:
        self.assertEqual(api_app.health(), {"status": "ok"})

        summary = api_app.api_summary()
        self.assertGreater(summary["total_gt_pairs"], 0)

        inv = api_app.api_inventory()
        self.assertIn("files", inv)

        files_res = api_app.api_files(folder="seg_dataset")
        self.assertGreater(len(files_res["subfolders"]), 0)

        img_path = str(self.root / "seg_dataset" / "images" / "frame_0001.png")
        mask_path = str(self.root / "seg_dataset" / "FinalImageMask_Floor" / "frame_0001.png")
        raw_res = api_app.api_raw(path=img_path)
        self.assertEqual(raw_res.media_type, "image/png")

        json_path = str(self.root / "detection" / "annotations" / "frame_0000.json")
        prev_res = api_app.api_preview(path=json_path)
        self.assertEqual(prev_res["type"], "text")

        diag_res = api_app.api_diagnostics(image_path=img_path, mask_path=mask_path)
        self.assertTrue(diag_res["ready_for_training"])

        models_res = api_app.api_models()
        model_names = {m["name"] for m in models_res["models"]}
        self.assertEqual(model_names, {"deeplabv3", "segformer", "faster_rcnn"})

        seg_data = api_app.api_dataset_inspect(folder="seg_dataset")
        self.assertEqual(seg_data["paired_images"], 4)
        self.assertEqual(seg_data["classes"], ["Floor", "Rock"])
        self.assertTrue(seg_data["trainable"])
        self.assertEqual(seg_data["suggested_task"], "segmentation")

        det_data = api_app.api_dataset_inspect(folder="detection")
        self.assertEqual(det_data["paired_images"], 4)
        self.assertTrue(det_data["trainable"])
        self.assertEqual(det_data["suggested_task"], "detection")
        self.assertGreater(len(det_data["classes"]), 0)

        p_data = api_app.api_preprocess_preview(
            api_app.PreprocessPreviewRequest(
                folder="seg_dataset",
                model_name="deeplabv3",
                image_size=(32, 32),
                tensor_dtype="float32",
                classes_to_train=["Floor", "Rock"],
                sample_index=0,
            )
        )
        self.assertTrue(p_data["image_base64"].startswith("data:image/png;base64,"))
        self.assertEqual(p_data["tensor_shape"], [3, 32, 32])

        with self.assertRaises(HTTPException) as ctx:
            api_app.api_train_start(
                api_app.TrainRequest(folder="empty_folder", model_name="deeplabv3")
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_inventory_rescan_picks_up_new_files(self) -> None:
        before_names = {f["name"] for f in api_app.api_inventory()["files"]}
        self.assertNotIn("newly_added.png", before_names)

        new_img = self.root / "empty_folder" / "newly_added.png"
        Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8)).save(new_img)

        res = api_app.api_inventory_rescan()
        self.assertEqual(res["status"], "ok")
        self.assertGreater(res["num_files"], len(before_names))

        after_names = {f["name"] for f in api_app.api_inventory()["files"]}
        self.assertIn("newly_added.png", after_names)

    def test_deeplabv3_end_to_end_training_and_runs(self) -> None:
        ckpt_dir = str(self.root / "checkpoints")
        start_res = api_app.api_train_start(
            api_app.TrainRequest(
                folder="seg_dataset",
                model_name="deeplabv3",
                preprocess=api_app.PreprocessBody(
                    image_size=(32, 32),
                    tensor_dtype="float32",
                    classes_to_train=["Floor", "Rock"],
                ),
                training=api_app.TrainingParamsBody(
                    epochs=1,
                    batch_size=2,
                    learning_rate=0.001,
                    val_split=0.25,
                    pretrained=False,
                    checkpoint_dir=ckpt_dir,
                ),
            )
        )
        run_id = start_res["run_id"]

        final = self._poll_until_done(run_id, timeout_s=60.0)
        self.assertEqual(final["status"], "completed", final.get("error"))
        self.assertEqual(final["current_epoch"], 1)
        self.assertIsNotNone(final["train_loss"])
        self.assertTrue(np.isfinite(final["train_loss"]))
        self.assertTrue(Path(final["checkpoint_path"]).exists())

        runs_res = api_app.api_results_runs()
        run_ids = [r["run_id"] for r in runs_res["runs"]]
        self.assertIn(run_id, run_ids)

    def test_faster_rcnn_end_to_end_training(self) -> None:
        ckpt_dir = str(self.root / "checkpoints_det")
        start_res = api_app.api_train_start(
            api_app.TrainRequest(
                folder="detection",
                model_name="faster_rcnn",
                preprocess=api_app.PreprocessBody(
                    image_size=(64, 64),
                    tensor_dtype="float32",
                    classes_to_train=[],
                ),
                training=api_app.TrainingParamsBody(
                    epochs=1,
                    batch_size=2,
                    learning_rate=0.001,
                    val_split=0.25,
                    pretrained=False,
                    checkpoint_dir=ckpt_dir,
                ),
            )
        )
        run_id = start_res["run_id"]

        final = self._poll_until_done(run_id, timeout_s=60.0)
        self.assertEqual(final["status"], "completed", final.get("error"))
        self.assertEqual(final["current_epoch"], 1)
        self.assertEqual(final["primary_metric_name"], "val_map50")
        self.assertTrue(Path(final["checkpoint_path"]).exists())

    def test_segformer_end_to_end_training(self) -> None:
        ckpt_dir = str(self.root / "checkpoints_segformer")
        start_res = api_app.api_train_start(
            api_app.TrainRequest(
                folder="seg_dataset",
                model_name="segformer",
                preprocess=api_app.PreprocessBody(
                    image_size=(32, 32),
                    tensor_dtype="float32",
                    classes_to_train=["Floor", "Rock"],
                ),
                training=api_app.TrainingParamsBody(
                    epochs=1,
                    batch_size=2,
                    learning_rate=0.001,
                    val_split=0.25,
                    pretrained=False,
                    checkpoint_dir=ckpt_dir,
                ),
            )
        )
        run_id = start_res["run_id"]

        final = self._poll_until_done(run_id, timeout_s=60.0)
        self.assertEqual(final["status"], "completed", final.get("error"))
        self.assertEqual(final["current_epoch"], 1)
        self.assertEqual(final["primary_metric_name"], "val_miou")
        self.assertTrue(Path(final["checkpoint_path"]).exists())

    def test_fs_list_endpoint(self) -> None:
        seg_dir = self.root / "seg_dataset"
        res = api_app.api_fs_list(str(seg_dir))
        self.assertTrue(res["selectable"])
        self.assertEqual(Path(res["current"]), seg_dir.resolve())
        names = {d["name"] for d in res["dirs"]}
        self.assertIn("images", names)
        self.assertIn("FinalImageMask_Floor", names)

    def test_raw_colorize_low_value_mask(self) -> None:
        import io
        mask_path = self.root / "label_mask.png"
        Image.fromarray(np.array([[0, 1], [2, 0]], dtype=np.uint8), mode="L").save(mask_path)
        res = api_app.api_raw(str(mask_path), colorize=True)
        self.assertEqual(res.media_type, "image/png")
        with Image.open(io.BytesIO(res.body)) as out_im:
            self.assertEqual(out_im.mode, "RGB")
            arr = np.array(out_im)
            self.assertGreater(int(arr.max()), 100)

    def test_download_and_export_torchscript(self) -> None:
        import torch
        from ml.models import build_model
        from ml.trainer import CheckpointManager

        run_id = "export_test_run"
        old_ckpt_dir = os.environ.get("CHECKPOINT_DIR")
        os.environ["CHECKPOINT_DIR"] = str(self.root / "checkpoints")
        try:
            model = build_model("deeplabv3", num_classes=3, pretrained=False)
            CheckpointManager(self.root / "checkpoints").save(
                run_id=run_id, epoch=1, model=model, is_best=True
            )

            dl_res = api_app.api_download_checkpoint(run_id)
            self.assertTrue(Path(dl_res.path).exists())

            ts_res = api_app.api_export_model(run_id, format="torchscript", image_size=64)
            ts_path = Path(ts_res.path)
            self.assertTrue(ts_path.exists())
            loaded = torch.jit.load(str(ts_path))
            out = loaded(torch.randn(1, 3, 64, 64))
            self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
        finally:
            if old_ckpt_dir is None:
                os.environ.pop("CHECKPOINT_DIR", None)
            else:
                os.environ["CHECKPOINT_DIR"] = old_ckpt_dir


if __name__ == "__main__":
    unittest.main()
