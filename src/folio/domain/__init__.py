"""Domain layer: pure entities, geometric algorithms, image filters, and ports."""

from folio.domain.enhancement import VALID_ENHANCEMENT_MODES, apply_document_enhancement
from folio.domain.entities import (
    BatchIngestionRecord,
    BatchIngestionSummary,
    DocumentGeometry,
    ModelMetadata,
    ScanConfig,
    ScanResult,
)
from folio.domain.geometry import (
    compute_mask_iou,
    extract_quad_corners,
    find_dest,
    order_points,
    rectify_document,
)
from folio.domain.ports import ImageCodec, SegmentationEngine, TelemetrySink

__all__ = [
    "VALID_ENHANCEMENT_MODES",
    "BatchIngestionRecord",
    "BatchIngestionSummary",
    "DocumentGeometry",
    "ImageCodec",
    "ModelMetadata",
    "ScanConfig",
    "ScanResult",
    "SegmentationEngine",
    "TelemetrySink",
    "apply_document_enhancement",
    "compute_mask_iou",
    "extract_quad_corners",
    "find_dest",
    "order_points",
    "rectify_document",
]
