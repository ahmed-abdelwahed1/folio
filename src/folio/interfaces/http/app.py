"""FastAPI application factory wiring Clean Architecture layers."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from folio import __version__
from folio.application.scan_document import ScanDocumentUseCase
from folio.infrastructure.config import Settings
from folio.infrastructure.imaging.codec import PillowImageCodec
from folio.infrastructure.imaging.visualizer import render_scan_visualizations
from folio.infrastructure.pytorch.segmenter import PyTorchSegmentationEngine
from folio.interfaces.http.routes import build_router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Instantiate and wire the stateless Folio FastAPI web application."""
    cfg = settings or Settings.from_env()

    engine = PyTorchSegmentationEngine(
        backbone=cfg.default_backbone,
        weights_dir=cfg.weights_dir,
        prefer_cuda=cfg.prefer_cuda,
    )
    codec = PillowImageCodec()
    scan_use_case = ScanDocumentUseCase(engine=engine, visualizer=render_scan_visualizations)

    application = FastAPI(
        title="Folio — Semantic Document Scanner & Data Ingestion API",
        description=(
            "Stateless PyTorch DeepLabV3 document segmentation, geometric perspective "
            "rectification, and telemetry API."
        ),
        version=__version__,
    )

    if cfg.web_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(cfg.web_dir)), name="static")

    application.include_router(
        build_router(
            settings=cfg,
            engine=engine,
            codec=codec,
            scan_use_case=scan_use_case,
        )
    )
    return application
