"""Core domain entities and value objects for Folio.

This module has zero coupling to web frameworks, ML runtimes, or filesystem storage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

EnhanceMode = Literal["original", "clahe", "bw_adaptive"]
VALID_IMAGE_SIZES: tuple[int, ...] = (384, 512)


@dataclass(frozen=True)
class ScanConfig:
    """Validated configuration parameters for a single document scan."""

    image_size: int = 384
    buffer_px: int = 10
    enhance_mode: str = "original"

    def __post_init__(self) -> None:
        if self.image_size not in VALID_IMAGE_SIZES:
            raise ValueError(f"image_size must be one of {VALID_IMAGE_SIZES}, got {self.image_size}.")
        if not (0 <= self.buffer_px <= 100):
            raise ValueError(f"buffer_px must be within [0, 100], got {self.buffer_px}.")
        if self.enhance_mode not in ("original", "clahe", "bw_adaptive"):
            raise ValueError(
                f"enhance_mode must be 'original', 'clahe', or 'bw_adaptive', got '{self.enhance_mode}'."
            )


@dataclass(frozen=True)
class ModelMetadata:
    """Static and runtime descriptor for a registered segmentation model."""

    key: str
    label: str
    short_label: str
    architecture: str
    description: str
    checkpoint: str
    available: bool
    weight_size_mb: float
    total_params: int
    total_params_millions: float

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "label": self.label,
            "short_label": self.short_label,
            "architecture": self.architecture,
            "description": self.description,
            "checkpoint": self.checkpoint,
            "available": self.available,
            "weight_size_mb": self.weight_size_mb,
            "total_params": self.total_params,
            "total_params_millions": self.total_params_millions,
        }


@dataclass(frozen=True)
class DocumentGeometry:
    """Geometric metadata extracted from a segmented document contour."""

    input_dims: tuple[int, int]  # (width, height)
    output_dims: tuple[int, int]  # (width, height)
    original_corners: list[list[int]]
    src_corners: list[list[int]]
    dst_corners: list[list[int]]
    homography_matrix: list[list[float]]
    out_of_frame_padded: bool
    corner_method: str


@dataclass
class ScanResult:
    """Structured output of end-to-end document segmentation and rectification."""

    original_rgb: np.ndarray
    mask_binary_raw: np.ndarray
    mask_binary_rgb: np.ndarray
    mask_overlay_rgb: np.ndarray
    contour_overlay_rgb: np.ndarray
    scanned_rgb: np.ndarray
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    coverage_pct: float
    geometry: DocumentGeometry
    enhance_mode: str
    image_size: int
    buffer_px: int = 10

    @property
    def input_dims(self) -> tuple[int, int]:
        return self.geometry.input_dims

    @property
    def output_dims(self) -> tuple[int, int]:
        return self.geometry.output_dims

    @property
    def src_corners(self) -> list[list[int]]:
        return self.geometry.src_corners

    @property
    def dst_corners(self) -> list[list[int]]:
        return self.geometry.dst_corners

    @property
    def homography_matrix(self) -> list[list[float]]:
        return self.geometry.homography_matrix

    @property
    def out_of_frame_padded(self) -> bool:
        return self.geometry.out_of_frame_padded

    @property
    def corner_method(self) -> str:
        return self.geometry.corner_method


@dataclass(frozen=True)
class BatchIngestionRecord:
    """Lineage and telemetry record emitted per processed document in batch ETL."""

    record_id: str
    source_path: str
    source_filename: str
    source_sha256: str
    output_path: str | None
    output_sha256: str | None
    status: Literal["success", "quarantined"]
    error_reason: str | None
    input_width: int
    input_height: int
    output_width: int
    output_height: int
    coverage_pct: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    corner_method: str
    out_of_frame_padded: bool
    enhance_mode: str
    image_size: int
    processed_at_utc: str

    def to_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id,
            "source_path": self.source_path,
            "source_filename": self.source_filename,
            "source_sha256": self.source_sha256,
            "output_path": self.output_path,
            "output_sha256": self.output_sha256,
            "status": self.status,
            "error_reason": self.error_reason,
            "input_width": self.input_width,
            "input_height": self.input_height,
            "output_width": self.output_width,
            "output_height": self.output_height,
            "coverage_pct": self.coverage_pct,
            "inference_ms": self.inference_ms,
            "postprocess_ms": self.postprocess_ms,
            "total_ms": self.total_ms,
            "corner_method": self.corner_method,
            "out_of_frame_padded": self.out_of_frame_padded,
            "enhance_mode": self.enhance_mode,
            "image_size": self.image_size,
            "processed_at_utc": self.processed_at_utc,
        }


@dataclass(frozen=True)
class BatchIngestionSummary:
    """Aggregate metrics for a batch document ingestion ETL run."""

    run_id: str
    total_discovered: int
    succeeded: int
    quarantined: int
    mean_inference_ms: float
    mean_total_ms: float
    mean_coverage_pct: float
    ledger_path: str
    csv_summary_path: str
    records: list[BatchIngestionRecord] = field(default_factory=list)
