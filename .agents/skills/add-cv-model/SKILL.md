---
name: add-cv-model
description: Step-by-step workflow for adding a new computer vision model (segmentation or detection) to cv-platform-backend and verifying it offline.
---

# Adding a New CV Model

Follow these steps whenever registering a new model in `cv-platform-backend`:

1. **Register Model Metadata & Builder (`cv-platform-backend/ml/models.py`)**
   - Add a `ModelSpec` entry to `SUPPORTED_MODELS` with `name`, `display_name`, `task` (`"segmentation"` or `"detection"`), `default_image_size`, and `description`.
   - Implement instantiation in `build_model(name, num_classes, pretrained=False)`.
   - Ensure `pretrained=False` never triggers network downloads (set `weights=None` and `weights_backbone=None`).

2. **Check Preprocessing (`cv-platform-backend/ml/preprocessing.py`)**
   - Verify `PreprocessConfig` and `preprocess_sample()` handle the model's expected input range, normalization, and target format (`[H, W]` long mask for segmentation; `{boxes, labels}` dict for detection).
   - If the model handles normalization internally (like `torchvision` Faster R-CNN), document and handle it in `FolderTrainingDataset` (`cv-platform-backend/ml/runner.py`).

3. **Check Forward Pass & Evaluation (`cv-platform-backend/ml/runner.py`)**
   - Segmentation models: ensure `_forward_seg_logits()` extracts the tensor output and upsamples logits to match the target mask `(H, W)` if the model outputs downsampled logits.
   - Detection models: ensure `train_one_epoch()` sums the loss dict and `evaluate()` collects `[{'boxes', 'scores', 'labels'}]` predictions.

4. **Add Offline Unit Tests (`cv-platform-backend/tests/test_ml_pipeline.py`)**
   - Test `get_model_spec("<name>")`.
   - Test `preprocess_sample()` output shapes and dtypes.
   - Test `build_model("<name>", num_classes=3, pretrained=False)` without network access.

5. **Verify**
   ```powershell
   cd cv-platform-backend
   python -m unittest discover -s tests -p "test_*.py"
   ```
