"""PyTorch DeepLabV3 MobileNetV3-Large model construction, checkpoint loading, and caching."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

from folio.domain.entities import ModelMetadata
from folio.infrastructure.config import PROJECT_ROOT

DEFAULT_WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEFAULT_BACKBONE = "mbv3"

MODEL_SPECS: dict[str, dict[str, str]] = {
    "mbv3": {
        "key": "mbv3",
        "label": "DeepLabV3 MobileNetV3-Large",
        "short_label": "MobileNetV3-Large",
        "checkpoint": "model_mbv3_iou_mix_2C049.pth",
        "architecture": "MobileNetV3-Large + ASPP Head",
        "description": "Lightweight mobile backbone optimized for fast, accurate CPU document segmentation.",
    },
}

_MODEL_CACHE: dict[tuple[str, str, str], nn.Module] = {}


def get_available_device(prefer_cuda: bool = False) -> torch.device:
    """Return the execution device (defaults to CPU for deterministic serving)."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def prepare_training_model(num_classes: int = 2, backbone: str = DEFAULT_BACKBONE) -> nn.Module:
    """Create a DeepLabV3 MobileNetV3-Large model initialized with pretrained weights."""
    if backbone != DEFAULT_BACKBONE:
        raise ValueError(f"Unsupported backbone '{backbone}'. Only '{DEFAULT_BACKBONE}' is configured.")
    model = deeplabv3_mobilenet_v3_large(weights="DEFAULT")
    model.classifier[4] = nn.LazyConv2d(num_classes, 1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.LazyConv2d(num_classes, 1)
    return model


def _build_inference_architecture(num_classes: int = 2, backbone: str = DEFAULT_BACKBONE) -> nn.Module:
    """Build an uninitialized DeepLabV3 MobileNetV3-Large architecture for checkpoint loading."""
    if backbone != DEFAULT_BACKBONE:
        raise ValueError(f"Unsupported inference backbone '{backbone}'. Expected '{DEFAULT_BACKBONE}'.")
    return deeplabv3_mobilenet_v3_large(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
        aux_loss=True,
    )


def load_segmentation_model(
    backbone: str = DEFAULT_BACKBONE,
    num_classes: int = 2,
    weights_dir: Path | str | None = None,
    device: torch.device | None = None,
    use_cache: bool = True,
) -> nn.Module:
    """Load the trained DeepLabV3 MobileNetV3-Large checkpoint for evaluation."""
    if backbone not in MODEL_SPECS:
        raise ValueError(f"Unknown backbone '{backbone}'. Must be one of {list(MODEL_SPECS)}.")

    target_device = device or get_available_device(prefer_cuda=False)
    resolved_dir = Path(weights_dir).resolve() if weights_dir else DEFAULT_WEIGHTS_DIR
    cache_key = (backbone, str(target_device), str(resolved_dir))
    if use_cache and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    checkpoint_path = resolved_dir / MODEL_SPECS[backbone]["checkpoint"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found at '{checkpoint_path}'. "
            "Ensure pretrained weights are placed in the weights/ directory."
        )

    model = _build_inference_architecture(num_classes=num_classes, backbone=backbone)
    model.to(target_device)

    checkpoint = torch.load(checkpoint_path, map_location=target_device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # Warm-up pass initializes lazy buffers and stabilizes first-inference latency.
    with torch.inference_mode():
        _ = model(torch.zeros((1, 3, 384, 384), device=target_device))

    if use_cache:
        _MODEL_CACHE[cache_key] = model

    return model


def get_model_stats(
    backbone: str = DEFAULT_BACKBONE,
    weights_dir: Path | str | None = None,
) -> ModelMetadata:
    """Return parameter count, checkpoint size, and availability metadata."""
    if backbone not in MODEL_SPECS:
        raise ValueError(f"Unknown backbone '{backbone}'.")

    spec = MODEL_SPECS[backbone]
    resolved_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
    checkpoint_path = resolved_dir / spec["checkpoint"]
    available = checkpoint_path.is_file()
    weight_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 2) if available else 0.0

    model = _build_inference_architecture(num_classes=2, backbone=backbone)
    total_params = sum(p.numel() for p in model.parameters())

    return ModelMetadata(
        key=backbone,
        label=spec["label"],
        short_label=spec["short_label"],
        architecture=spec["architecture"],
        description=spec["description"],
        checkpoint=spec["checkpoint"],
        available=available,
        weight_size_mb=weight_size_mb,
        total_params=total_params,
        total_params_millions=round(total_params / 1_000_000, 2),
    )
