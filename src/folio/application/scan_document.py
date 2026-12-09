"""Single-document segmentation and perspective rectification use case."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from folio.domain.enhancement import apply_document_enhancement
from folio.domain.entities import ScanConfig, ScanResult
from folio.domain.geometry import rectify_document
from folio.domain.ports import SegmentationEngine

VisualizerFn = Callable[
    [np.ndarray, np.ndarray, list[list[int]]],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]


class ScanDocumentUseCase:
    """Orchestrates end-to-end semantic segmentation, rectification, and visualization."""

    def __init__(
        self,
        engine: SegmentationEngine,
        visualizer: VisualizerFn,
    ) -> None:
        self._engine = engine
        self._visualizer = visualizer

    def execute(
        self,
        image_rgb: np.ndarray,
        config: ScanConfig | None = None,
    ) -> ScanResult:
        """Run the 5-stage document scanning pipeline on an HxWx3 RGB uint8 array."""
        if image_rgb is None or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("Expected an HxWx3 RGB uint8 image array.")

        cfg = config or ScanConfig()
        t_start = time.perf_counter()
        im_h, im_w = image_rgb.shape[:2]

        mask_small, inference_ms = self._engine.segment(image_rgb, image_size=cfg.image_size)

        t_post_start = time.perf_counter()
        coverage_pct = float((mask_small > 0).mean() * 100.0)

        warped_rgb, geometry = rectify_document(
            image_rgb=image_rgb,
            mask_small=mask_small,
            image_size=cfg.image_size,
            buffer_px=cfg.buffer_px,
        )
        scanned_rgb = apply_document_enhancement(warped_rgb, mode=cfg.enhance_mode)

        full_res_mask = cv2.resize(mask_small * 255, (im_w, im_h), interpolation=cv2.INTER_NEAREST)
        mask_binary_rgb, mask_overlay_rgb, contour_overlay_rgb = self._visualizer(
            image_rgb,
            full_res_mask,
            geometry.original_corners,
        )

        postprocess_ms = (time.perf_counter() - t_post_start) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return ScanResult(
            original_rgb=image_rgb,
            mask_binary_raw=mask_small,
            mask_binary_rgb=mask_binary_rgb,
            mask_overlay_rgb=mask_overlay_rgb,
            contour_overlay_rgb=contour_overlay_rgb,
            scanned_rgb=scanned_rgb,
            inference_ms=round(inference_ms, 2),
            postprocess_ms=round(postprocess_ms, 2),
            total_ms=round(total_ms, 2),
            coverage_pct=round(coverage_pct, 2),
            geometry=geometry,
            enhance_mode=cfg.enhance_mode,
            image_size=cfg.image_size,
            buffer_px=cfg.buffer_px,
        )
