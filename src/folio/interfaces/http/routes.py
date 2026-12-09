"""FastAPI route definitions wired via Clean Architecture dependency injection."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from folio import __version__
from folio.application.scan_document import ScanDocumentUseCase
from folio.domain.entities import ScanConfig
from folio.domain.ports import ImageCodec, SegmentationEngine
from folio.infrastructure.config import Settings
from folio.interfaces.http.schemas import (
    HealthResponse,
    InfoResponse,
    ModelInfoResponse,
    ScanImagesPayload,
    ScanResponse,
    SourceExplorerResponse,
    SourceFileEntry,
    SystemSpecResponse,
)

CURATED_SOURCE_FILES: list[tuple[str, str]] = [
    ("src/folio/domain/entities.py", "Domain"),
    ("src/folio/domain/geometry.py", "Domain"),
    ("src/folio/domain/ports.py", "Domain"),
    ("src/folio/application/scan_document.py", "Application"),
    ("src/folio/application/batch_ingest.py", "Application"),
    ("src/folio/infrastructure/pytorch/segmenter.py", "Infrastructure"),
    ("src/folio/infrastructure/pytorch/loss_metrics.py", "Infrastructure"),
    ("src/folio/data_pipeline/quality.py", "Data Pipeline"),
    ("src/folio/data_pipeline/splitter.py", "Data Pipeline"),
    ("src/folio/interfaces/http/routes.py", "Interfaces"),
]

ARCHITECTURE_LAYERS: list[dict[str, str]] = [
    {
        "layer": "Domain",
        "module": "src/folio/domain/",
        "responsibility": "Immutable entities, projective geometry, out-of-frame recovery, readability filters, and abstract Protocol ports.",
    },
    {
        "layer": "Application",
        "module": "src/folio/application/",
        "responsibility": "Single-document scan orchestration and Bronze-to-Gold batch ingestion ETL with SHA-256 lineage tracking.",
    },
    {
        "layer": "Infrastructure",
        "module": "src/folio/infrastructure/",
        "responsibility": "PyTorch DeepLabV3 MobileNetV3-Large inference adapter, ComboSegmentationLoss, EXIF image codecs, and JSONL/CSV telemetry.",
    },
    {
        "layer": "Data Pipeline",
        "module": "src/folio/data_pipeline/",
        "responsibility": "Deterministic synthetic compositing, automated data quality gates, and leakage-verified document-disjoint dataset splitting.",
    },
    {
        "layer": "Interfaces",
        "module": "src/folio/interfaces/",
        "responsibility": "Stateless FastAPI REST server, interactive web workbench, and data engineering CLI.",
    },
]


def build_router(
    settings: Settings,
    engine: SegmentationEngine,
    codec: ImageCodec,
    scan_use_case: ScanDocumentUseCase,
) -> APIRouter:
    """Create the HTTP API router bound to concrete application dependencies."""
    router = APIRouter()

    @router.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(settings.web_dir / "index.html")

    @router.get("/health", response_model=HealthResponse)
    def health_check() -> HealthResponse:
        meta = engine.metadata()
        return HealthResponse(
            status="ok" if meta.available else "degraded",
            device=engine.device_name,
            model_available=meta.available,
            version=__version__,
        )

    @router.get("/api/info", response_model=InfoResponse)
    def get_info() -> InfoResponse:
        meta = engine.metadata()
        model_payload = ModelInfoResponse(**meta.to_dict())
        system = SystemSpecResponse(
            name="Folio",
            version=__version__,
            tagline="Semantic Document Segmentation, Perspective Rectification & Batch Data Ingestion Engine",
            architecture_style="Clean Architecture (Domain / Application / Infrastructure / Data Pipeline / Interfaces)",
            classes=["Background (0)", "Document (1)"],
            loss_function="ComboSegmentationLoss = BCE(sigmoid(logits), y) + (1 - IoU)",
            default_input_resolution="3 x 384 x 384",
            pipeline_layers=ARCHITECTURE_LAYERS,
            attribution=(
                "DeepLabV3 document segmentation approach adapted from LearnOpenCV "
                "(spmallick/learnopencv)."
            ),
            source_url=(
                "https://github.com/spmallick/learnopencv/tree/master/"
                "Document-Scanner-Custom-Semantic-Segmentation-using-PyTorch-DeepLabV3"
            ),
        )
        return InfoResponse(
            system=system,
            device=engine.device_name,
            model=model_payload,
            models=[model_payload],
        )

    @router.post("/api/scan", response_model=ScanResponse)
    async def scan_endpoint(
        file: UploadFile = File(...),
        image_size: int = Form(default=384),
        enhance_mode: str = Form(default="original"),
        buffer_px: int = Form(default=10),
    ) -> ScanResponse:
        try:
            config = ScanConfig(
                image_size=image_size,
                enhance_mode=enhance_mode,
                buffer_px=buffer_px,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not file.filename:
            raise HTTPException(status_code=400, detail="No image filename provided.")

        ext = Path(file.filename).suffix.lower()
        if ext not in settings.allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension '{ext}'. Upload PNG, JPG, JPEG, WEBP, or BMP.",
            )

        raw_bytes = await file.read()
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > settings.max_upload_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file exceeds configured size limit.")

        try:
            image_rgb = codec.decode_bytes(raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            res = scan_use_case.execute(image_rgb=image_rgb, config=config)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        meta = engine.metadata()
        return ScanResponse(
            source_name=Path(file.filename).name,
            source_size_kb=round(len(raw_bytes) / 1024.0, 1),
            backbone=meta.key,
            model_label=meta.label,
            short_label=meta.short_label,
            device=engine.device_name,
            image_size=res.image_size,
            enhance_mode=res.enhance_mode,
            buffer_px=res.buffer_px,
            inference_ms=res.inference_ms,
            postprocess_ms=res.postprocess_ms,
            total_ms=res.total_ms,
            coverage_pct=res.coverage_pct,
            input_dims=list(res.input_dims),
            output_dims=list(res.output_dims),
            src_corners=res.src_corners,
            dst_corners=res.dst_corners,
            homography_matrix=res.homography_matrix,
            out_of_frame_padded=res.out_of_frame_padded,
            corner_method=res.corner_method,
            images=ScanImagesPayload(
                original=codec.encode_data_uri(res.original_rgb, ext="jpg", max_side=1200),
                mask_binary=codec.encode_data_uri(res.mask_binary_rgb, ext="png", max_side=1000),
                mask_overlay=codec.encode_data_uri(res.mask_overlay_rgb, ext="jpg", max_side=1200),
                contour_overlay=codec.encode_data_uri(res.contour_overlay_rgb, ext="jpg", max_side=1200),
                scanned=codec.encode_data_uri(res.scanned_rgb, ext="png", max_side=1600),
            ),
        )

    @router.get("/api/source", response_model=SourceExplorerResponse)
    def get_source_files() -> SourceExplorerResponse:
        files: list[SourceFileEntry] = []
        total_lines = 0
        for rel_path, layer in CURATED_SOURCE_FILES:
            abs_path = settings.project_root / rel_path
            if abs_path.is_file():
                content = abs_path.read_text(encoding="utf-8")
                line_count = len(content.splitlines())
                total_lines += line_count
                files.append(
                    SourceFileEntry(
                        path=rel_path,
                        layer=layer,
                        lines=line_count,
                        content=content,
                    )
                )
        return SourceExplorerResponse(
            file_count=len(files),
            total_lines=total_lines,
            files=files,
        )

    return router
