"""Pure unit tests for the Folio domain layer (no ML model or HTTP dependencies)."""

from __future__ import annotations

import numpy as np
import pytest

from folio.domain.enhancement import apply_document_enhancement
from folio.domain.entities import ScanConfig
from folio.domain.geometry import compute_mask_iou, find_dest, order_points, rectify_document


def test_scan_config_validation() -> None:
    cfg = ScanConfig(image_size=384, buffer_px=10, enhance_mode="clahe")
    assert cfg.image_size == 384

    with pytest.raises(ValueError, match="image_size"):
        ScanConfig(image_size=256)

    with pytest.raises(ValueError, match="buffer_px"):
        ScanConfig(buffer_px=150)

    with pytest.raises(ValueError, match="enhance_mode"):
        ScanConfig(enhance_mode="sepia")


def test_order_points_and_find_dest() -> None:
    shuffled = [[420, 610], [80, 90], [95, 590], [410, 105]]
    ordered = order_points(shuffled)
    assert ordered == [[80, 90], [410, 105], [420, 610], [95, 590]]

    dst = find_dest(ordered)
    assert dst[0] == [0, 0]
    assert dst[2][0] > 300
    assert dst[2][1] > 450


def test_order_points_invalid_shape_raises() -> None:
    with pytest.raises(ValueError, match="4 2D corner points"):
        order_points([[0, 0], [10, 10]])


def test_document_enhancement_modes() -> None:
    sample = np.full((120, 90, 3), 210, dtype=np.uint8)
    sample[30:50, 20:70] = 40

    for mode in ("original", "clahe", "bw_adaptive"):
        out = apply_document_enhancement(sample, mode=mode)
        assert out.shape == sample.shape
        assert out.dtype == np.uint8

    with pytest.raises(ValueError, match="Unsupported enhancement mode"):
        apply_document_enhancement(sample, mode="invalid")


def test_compute_mask_iou() -> None:
    mask_a = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    mask_b = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    assert compute_mask_iou(mask_a, mask_b) == pytest.approx(0.5, abs=1e-6)

    empty = np.zeros((4, 4), dtype=np.uint8)
    assert compute_mask_iou(empty, empty) == pytest.approx(1.0, abs=1e-6)


def test_rectify_document_fallback_on_empty_mask() -> None:
    image = np.full((240, 320, 3), 180, dtype=np.uint8)
    empty_mask = np.zeros((384, 384), dtype=np.uint8)
    warped, geometry = rectify_document(image, empty_mask, image_size=384, buffer_px=10)
    assert geometry.corner_method == "fallback_frame"
    assert warped.ndim == 3 and warped.shape[2] == 3
