"""Integration tests for PyTorch DeepLabV3 inference, losses, and end-to-end scanning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from folio.application.scan_document import ScanDocumentUseCase
from folio.domain.entities import ScanConfig
from folio.infrastructure.imaging.codec import PillowImageCodec
from folio.infrastructure.imaging.visualizer import render_scan_visualizations
from folio.infrastructure.pytorch.loss_metrics import ComboSegmentationLoss, SegmentationMetric
from folio.infrastructure.pytorch.model_registry import get_available_device, load_segmentation_model
from folio.infrastructure.pytorch.segmenter import PyTorchSegmentationEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES_DIR = PROJECT_ROOT / "test_images"
WEIGHTS_DIR = PROJECT_ROOT / "weights"

EXPECTED_SAMPLES = [
    "IMG-5896.jpg",
    "IMG-5897.jpg",
    "IMG-5898.jpg",
    "IMG_20220721_162757.jpg",
    "IMG_20220721_162811.jpg",
    "corner-outside-frame.jpg",
]


def test_combo_loss_and_iou_metric() -> None:
    targets = torch.zeros((1, 2, 16, 16), dtype=torch.float32)
    targets[:, 0, :8, :] = 1.0
    targets[:, 1, 8:, :] = 1.0

    perfect_logits = torch.full((1, 2, 16, 16), -12.0, dtype=torch.float32)
    perfect_logits[:, 0, :8, :] = 12.0
    perfect_logits[:, 1, 8:, :] = 12.0
    disjoint_logits = -perfect_logits

    loss_fn = ComboSegmentationLoss(use_dice=False)
    iou_fn = SegmentationMetric(num_classes=2, use_dice=False)
    dice_fn = SegmentationMetric(num_classes=2, use_dice=True)

    assert loss_fn(perfect_logits, targets).item() < 0.01
    assert loss_fn(disjoint_logits, targets).item() > 1.0
    assert iou_fn(perfect_logits, targets).item() == pytest.approx(1.0, abs=1e-4)
    assert dice_fn(perfect_logits, targets).item() == pytest.approx(1.0, abs=1e-4)
    assert iou_fn(disjoint_logits, targets).item() < 0.01


def test_model_loading_mbv3() -> None:
    device = get_available_device(prefer_cuda=False)
    model = load_segmentation_model(backbone="mbv3", weights_dir=WEIGHTS_DIR, device=device)
    dummy = torch.zeros((1, 3, 384, 384), device=device)
    with torch.inference_mode():
        out = model(dummy)["out"]
    assert tuple(out.shape) == (1, 2, 384, 384)


def test_scan_all_six_bundled_test_images() -> None:
    engine = PyTorchSegmentationEngine(backbone="mbv3", weights_dir=WEIGHTS_DIR, prefer_cuda=False)
    use_case = ScanDocumentUseCase(engine=engine, visualizer=render_scan_visualizations)
    codec = PillowImageCodec()
    cfg = ScanConfig(image_size=384, buffer_px=10, enhance_mode="original")

    for name in EXPECTED_SAMPLES:
        path = TEST_IMAGES_DIR / name
        assert path.is_file(), f"Missing sample {name}"
        rgb = codec.decode_bytes(path.read_bytes())

        res = use_case.execute(rgb, config=cfg)
        assert res.scanned_rgb.ndim == 3 and res.scanned_rgb.shape[2] == 3
        assert res.scanned_rgb.dtype == np.uint8
        assert res.output_dims[0] > 100 and res.output_dims[1] > 100
        assert len(res.src_corners) == 4 and len(res.dst_corners) == 4
        assert 5.0 <= res.coverage_pct <= 98.0
        assert len(res.homography_matrix) == 3

        if name == "corner-outside-frame.jpg":
            assert res.out_of_frame_padded is True
