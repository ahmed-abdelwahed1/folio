"""Command-line interface for Folio document scanning and Data Engineering ETL workflows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from folio.application.batch_ingest import BatchIngestionPipeline
from folio.application.scan_document import ScanDocumentUseCase
from folio.data_pipeline.quality import validate_dataset_pair_directory
from folio.data_pipeline.splitter import split_document_dataset
from folio.domain.entities import ScanConfig
from folio.infrastructure.config import Settings
from folio.infrastructure.imaging.codec import PillowImageCodec
from folio.infrastructure.imaging.visualizer import render_scan_visualizations
from folio.infrastructure.pytorch.segmenter import PyTorchSegmentationEngine
from folio.infrastructure.telemetry.ledger import FileTelemetryLedger


def _build_scan_stack(settings: Settings) -> tuple[ScanDocumentUseCase, PillowImageCodec]:
    engine = PyTorchSegmentationEngine(
        backbone=settings.default_backbone,
        weights_dir=settings.weights_dir,
        prefer_cuda=settings.prefer_cuda,
    )
    codec = PillowImageCodec()
    use_case = ScanDocumentUseCase(engine=engine, visualizer=render_scan_visualizations)
    return use_case, codec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="folio",
        description="Folio: Semantic Document Segmentation, Rectification & Batch ETL CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. serve
    serve_p = sub.add_parser("serve", help="Start the stateless FastAPI web workbench")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    # 2. scan
    scan_p = sub.add_parser("scan", help="Segment and rectify a single document photograph")
    scan_p.add_argument("input_path", type=Path, help="Path to source image file")
    scan_p.add_argument("output_path", type=Path, help="Destination path for rectified PNG/JPG")
    scan_p.add_argument("--image-size", type=int, choices=[384, 512], default=384)
    scan_p.add_argument("--enhance", choices=["original", "clahe", "bw_adaptive"], default="original")
    scan_p.add_argument("--buffer-px", type=int, default=10)

    # 3. batch-ingest
    batch_p = sub.add_parser(
        "batch-ingest",
        help="Run Bronze-to-Gold batch document ingestion with SHA-256 lineage ledgers",
    )
    batch_p.add_argument("--input-dir", type=Path, required=True, help="Raw document image directory")
    batch_p.add_argument("--output-dir", type=Path, required=True, help="Target output directory")
    batch_p.add_argument("--image-size", type=int, choices=[384, 512], default=384)
    batch_p.add_argument("--enhance", choices=["original", "clahe", "bw_adaptive"], default="original")
    batch_p.add_argument("--buffer-px", type=int, default=10)
    batch_p.add_argument("--min-coverage", type=float, default=1.0)
    batch_p.add_argument("--run-id", type=str, default=None)

    # 4. validate-dataset
    val_p = sub.add_parser("validate-dataset", help="Run automated quality gates on image/mask pairs")
    val_p.add_argument("--images-dir", type=Path, required=True)
    val_p.add_argument("--masks-dir", type=Path, required=True)
    val_p.add_argument("--min-fg-ratio", type=float, default=0.01)
    val_p.add_argument("--max-fg-ratio", type=float, default=0.99)

    # 5. split-dataset
    split_p = sub.add_parser(
        "split-dataset",
        help="Create a leakage-verified document-disjoint train/valid split with SHA-256 manifest",
    )
    split_p.add_argument("--images-dir", type=Path, required=True)
    split_p.add_argument("--masks-dir", type=Path, required=True)
    split_p.add_argument("--output-dir", type=Path, required=True)
    split_p.add_argument("--val-ratio", type=float, default=0.2)
    split_p.add_argument("--max-dim", type=int, default=480)
    split_p.add_argument("--seed", type=int, default=42)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "serve":
        uvicorn.run("app:app", host=args.host, port=args.port, reload=False)
        return 0

    if args.command == "scan":
        use_case, codec = _build_scan_stack(settings)
        raw = args.input_path.read_bytes()
        rgb = codec.decode_bytes(raw)
        cfg = ScanConfig(image_size=args.image_size, enhance_mode=args.enhance, buffer_px=args.buffer_px)
        result = use_case.execute(rgb, config=cfg)
        codec.save_rgb(result.scanned_rgb, args.output_path)
        print(
            json.dumps(
                {
                    "input": str(args.input_path),
                    "output": str(args.output_path),
                    "input_dims": list(result.input_dims),
                    "output_dims": list(result.output_dims),
                    "coverage_pct": result.coverage_pct,
                    "inference_ms": result.inference_ms,
                    "total_ms": result.total_ms,
                    "out_of_frame_padded": result.out_of_frame_padded,
                    "corner_method": result.corner_method,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "batch-ingest":
        use_case, codec = _build_scan_stack(settings)
        pipeline = BatchIngestionPipeline(
            scan_use_case=use_case,
            codec=codec,
            telemetry_sink=FileTelemetryLedger(),
            min_coverage_pct=args.min_coverage,
        )
        cfg = ScanConfig(image_size=args.image_size, enhance_mode=args.enhance, buffer_px=args.buffer_px)
        summary = pipeline.run(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            config=cfg,
            run_id=args.run_id,
        )
        print(
            json.dumps(
                {
                    "run_id": summary.run_id,
                    "total_discovered": summary.total_discovered,
                    "succeeded": summary.succeeded,
                    "quarantined": summary.quarantined,
                    "mean_inference_ms": summary.mean_inference_ms,
                    "mean_total_ms": summary.mean_total_ms,
                    "mean_coverage_pct": summary.mean_coverage_pct,
                    "ledger_path": summary.ledger_path,
                    "csv_summary_path": summary.csv_summary_path,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "validate-dataset":
        report = validate_dataset_pair_directory(
            images_dir=args.images_dir,
            masks_dir=args.masks_dir,
            min_fg_ratio=args.min_fg_ratio,
            max_fg_ratio=args.max_fg_ratio,
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.passed else 1

    if args.command == "split-dataset":
        summary = split_document_dataset(
            images_dir=args.images_dir,
            masks_dir=args.masks_dir,
            output_dir=args.output_dir,
            val_ratio=args.val_ratio,
            max_dim=args.max_dim,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "train_count": summary.train_count,
                    "valid_count": summary.valid_count,
                    "document_groups": summary.document_groups,
                    "leakage_verified_zero": summary.leakage_verified_zero,
                    "manifest_path": summary.manifest_path,
                    "seed": summary.seed,
                },
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
