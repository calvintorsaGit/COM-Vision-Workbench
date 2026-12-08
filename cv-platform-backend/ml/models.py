"""Model registry and factory for DeepLabV3, SegFormer, and Faster R-CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch.nn as nn


@dataclass(frozen=True)
class ModelSpec:
    name: str
    display_name: str
    task: str  # "segmentation" | "detection"
    default_image_size: tuple[int, int]
    description: str


SUPPORTED_MODELS: dict[str, ModelSpec] = {
    "deeplabv3": ModelSpec(
        name="deeplabv3",
        display_name="DeepLabV3 (ResNet-50)",
        task="segmentation",
        default_image_size=(512, 512),
        description="Semantic segmentation using torchvision DeepLabV3-ResNet50.",
    ),
    "segformer": ModelSpec(
        name="segformer",
        display_name="SegFormer (MiT-B0)",
        task="segmentation",
        default_image_size=(512, 512),
        description="Transformer-based semantic segmentation via Hugging Face transformers.",
    ),
    "faster_rcnn": ModelSpec(
        name="faster_rcnn",
        display_name="Faster R-CNN (ResNet-50 FPN)",
        task="detection",
        default_image_size=(640, 640),
        description="Two-stage object detection using torchvision Faster R-CNN.",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(SUPPORTED_MODELS)}")
    return SUPPORTED_MODELS[name]


def build_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Instantiate a model configured for `num_classes`."""
    spec = get_model_spec(name)

    if spec.name == "deeplabv3":
        from torchvision.models.segmentation import deeplabv3_resnet50

        # When num_classes != 21, torchvision rejects full COCO weights="DEFAULT".
        # Use pretrained ImageNet ResNet-50 backbone weights with a custom num_classes head.
        weights_backbone = "DEFAULT" if pretrained else None
        return deeplabv3_resnet50(
            weights=None,
            weights_backbone=weights_backbone,
            num_classes=num_classes,
        )

    if spec.name == "faster_rcnn":
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        weights = "DEFAULT" if pretrained else None
        weights_backbone = "DEFAULT" if pretrained else None
        model = fasterrcnn_resnet50_fpn(weights=weights, weights_backbone=weights_backbone)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if spec.name == "segformer":
        try:
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
        except ImportError as exc:
            raise ImportError(
                "SegFormer requires the 'transformers' package. "
                "Install it with: pip install transformers"
            ) from exc

        if pretrained:
            return SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/mit-b0",
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        cfg = SegformerConfig(num_labels=num_classes)
        return SegformerForSemanticSegmentation(cfg)

    raise ValueError(f"Unsupported model: {name}")


def list_models_metadata() -> list[dict[str, Any]]:
    return [
        {
            "name": m.name,
            "display_name": m.display_name,
            "task": m.task,
            "default_image_size": list(m.default_image_size),
            "description": m.description,
        }
        for m in SUPPORTED_MODELS.values()
    ]
