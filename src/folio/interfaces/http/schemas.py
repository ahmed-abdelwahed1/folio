"""Pydantic response schemas for the Folio HTTP API."""

from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    device: str
    model_available: bool
    version: str


class ModelInfoResponse(BaseModel):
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


class SystemSpecResponse(BaseModel):
    name: str
    version: str
    tagline: str
    architecture_style: str
    classes: list[str]
    loss_function: str
    default_input_resolution: str
    pipeline_layers: list[dict[str, str]]
    attribution: str
    source_url: str


class InfoResponse(BaseModel):
    system: SystemSpecResponse
    device: str
    model: ModelInfoResponse
    models: list[ModelInfoResponse]


class ScanImagesPayload(BaseModel):
    original: str
    mask_binary: str
    mask_overlay: str
    contour_overlay: str
    scanned: str


class ScanResponse(BaseModel):
    source_name: str
    source_size_kb: float
    backbone: str
    model_label: str
    short_label: str
    device: str
    image_size: int
    enhance_mode: str
    buffer_px: int
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    coverage_pct: float
    input_dims: list[int]
    output_dims: list[int]
    src_corners: list[list[int]]
    dst_corners: list[list[int]]
    homography_matrix: list[list[float]]
    out_of_frame_padded: bool
    corner_method: str
    images: ScanImagesPayload


class SourceFileEntry(BaseModel):
    path: str
    layer: str
    lines: int
    content: str


class SourceExplorerResponse(BaseModel):
    file_count: int
    total_lines: int
    files: list[SourceFileEntry]
