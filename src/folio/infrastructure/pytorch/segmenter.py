"""PyTorch implementation of the domain `SegmentationEngine` port."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as torchvision_T

from folio.domain.entities import ModelMetadata
from folio.infrastructure.pytorch.model_registry import (
    DEFAULT_BACKBONE,
    get_available_device,
    get_model_stats,
    load_segmentation_model,
)

DATASET_MEAN: tuple[float, float, float] = (0.4611, 0.4359, 0.3905)
DATASET_STD: tuple[float, float, float] = (0.2193, 0.2150, 0.2109)


def image_preprocess_transforms(
    mean: tuple[float, float, float] = DATASET_MEAN,
    std: tuple[float, float, float] = DATASET_STD,
) -> torchvision_T.Compose:
    """Return torchvision preprocessing pipeline matching DeepLabV3 training stats."""
    return torchvision_T.Compose(
        [
            torchvision_T.ToTensor(),
            torchvision_T.Normalize(mean, std),
        ]
    )


class PyTorchSegmentationEngine:
    """Concrete DeepLabV3 MobileNetV3-Large inference adapter."""

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        weights_dir: Path | str | None = None,
        prefer_cuda: bool = False,
        model: nn.Module | None = None,
    ) -> None:
        self._backbone = backbone
        self._weights_dir = Path(weights_dir) if weights_dir else None
        self._device = get_available_device(prefer_cuda=prefer_cuda)
        self._model = model
        self._preprocess = image_preprocess_transforms()

    @property
    def device_name(self) -> str:
        return str(self._device)

    def _ensure_model(self) -> nn.Module:
        if self._model is None:
            self._model = load_segmentation_model(
                backbone=self._backbone,
                weights_dir=self._weights_dir,
                device=self._device,
                use_cache=True,
            )
        return self._model

    def metadata(self) -> ModelMetadata:
        return get_model_stats(backbone=self._backbone, weights_dir=self._weights_dir)

    def segment(self, image_rgb: np.ndarray, image_size: int = 384) -> tuple[np.ndarray, float]:
        """Run DeepLabV3 inference and return `(binary_mask_uint8, inference_ms)`."""
        model = self._ensure_model()
        resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_NEAREST)
        tensor_in = self._preprocess(resized).unsqueeze(0).to(self._device)

        t_start = time.perf_counter()
        with torch.inference_mode():
            logits = model(tensor_in)["out"]
        if self._device.type == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t_start) * 1000.0

        mask_small = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
        return mask_small, inference_ms
