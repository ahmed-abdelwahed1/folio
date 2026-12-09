"""Abstract domain ports enforcing Clean Architecture Dependency Inversion."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from folio.domain.entities import BatchIngestionRecord, ModelMetadata


@runtime_checkable
class SegmentationEngine(Protocol):
    """Port for executing semantic document segmentation on an RGB image."""

    @property
    def device_name(self) -> str:
        """Human-readable execution device identifier (e.g., 'cpu', 'cuda')."""
        ...

    def metadata(self) -> ModelMetadata:
        """Return model architecture, parameter count, and checkpoint metadata."""
        ...

    def segment(self, image_rgb: np.ndarray, image_size: int = 384) -> tuple[np.ndarray, float]:
        """Run semantic segmentation and return `(binary_mask_uint8, inference_ms)`."""
        ...


@runtime_checkable
class ImageCodec(Protocol):
    """Port for decoding raw bytes/files into RGB arrays and encoding outputs."""

    def decode_bytes(self, raw_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes into an EXIF-corrected HxWx3 RGB uint8 array."""
        ...

    def encode_data_uri(self, image_rgb: np.ndarray, ext: str = "png", max_side: int | None = None) -> str:
        """Encode an RGB array as an in-memory base64 data URI."""
        ...

    def save_rgb(self, image_rgb: np.ndarray, path: Path) -> bytes:
        """Persist an RGB image to disk and return the encoded file bytes."""
        ...


@runtime_checkable
class TelemetrySink(Protocol):
    """Port for recording structured lineage and ingestion telemetry records."""

    def write_records(
        self,
        records: list[BatchIngestionRecord],
        output_dir: Path,
        run_id: str,
    ) -> tuple[Path, Path]:
        """Persist batch ingestion records and return `(jsonl_path, csv_path)`."""
        ...
