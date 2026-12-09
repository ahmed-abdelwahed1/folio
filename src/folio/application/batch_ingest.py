"""Batch document ingestion ETL pipeline with lineage tracking and quarantine handling.

Follows a Bronze -> Silver -> Gold data engineering pattern:
- Bronze (Extract): Discovers raw images, computes SHA-256 content hashes, validates codecs.
- Silver (Transform): Executes semantic segmentation, quadrilateral fitting, perspective warp,
  and enforces minimum foreground coverage quality gates.
- Gold (Load): Writes rectified document artifacts, dead-letter quarantines invalid files,
  and persists structured JSONL + CSV lineage ledgers.
"""

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from folio.application.scan_document import ScanDocumentUseCase
from folio.domain.entities import BatchIngestionRecord, BatchIngestionSummary, ScanConfig
from folio.domain.ports import ImageCodec, TelemetrySink

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class BatchIngestionPipeline:
    """Idempotent batch ETL pipeline for high-volume document digitization."""

    def __init__(
        self,
        scan_use_case: ScanDocumentUseCase,
        codec: ImageCodec,
        telemetry_sink: TelemetrySink,
        min_coverage_pct: float = 1.0,
    ) -> None:
        self._scan_use_case = scan_use_case
        self._codec = codec
        self._telemetry_sink = telemetry_sink
        self._min_coverage_pct = min_coverage_pct

    def run(
        self,
        input_dir: Path,
        output_dir: Path,
        config: ScanConfig | None = None,
        run_id: str | None = None,
    ) -> BatchIngestionSummary:
        """Execute batch extraction, validation, rectification, and lineage persistence."""
        if not input_dir.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

        cfg = config or ScanConfig()
        resolved_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]

        rectified_dir = output_dir / "rectified"
        quarantine_dir = output_dir / "quarantine"
        rectified_dir.mkdir(parents=True, exist_ok=True)
        quarantine_dir.mkdir(parents=True, exist_ok=True)

        candidates = sorted(
            p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        records: list[BatchIngestionRecord] = []
        for idx, src_path in enumerate(candidates, start=1):
            raw_bytes = src_path.read_bytes()
            src_hash = _sha256_bytes(raw_bytes)
            record_id = f"{resolved_run_id}-{idx:04d}"
            ts_utc = datetime.now(timezone.utc).isoformat()

            try:
                image_rgb = self._codec.decode_bytes(raw_bytes)
                result = self._scan_use_case.execute(image_rgb, config=cfg)

                if result.coverage_pct < self._min_coverage_pct:
                    raise ValueError(
                        f"Foreground coverage {result.coverage_pct:.2f}% fell below quality gate "
                        f"({self._min_coverage_pct:.2f}%)."
                    )

                out_filename = f"{src_path.stem}_rectified.png"
                out_path = rectified_dir / out_filename
                out_bytes = self._codec.save_rgb(result.scanned_rgb, out_path)
                out_hash = _sha256_bytes(out_bytes)

                records.append(
                    BatchIngestionRecord(
                        record_id=record_id,
                        source_path=str(src_path),
                        source_filename=src_path.name,
                        source_sha256=src_hash,
                        output_path=str(out_path),
                        output_sha256=out_hash,
                        status="success",
                        error_reason=None,
                        input_width=result.input_dims[0],
                        input_height=result.input_dims[1],
                        output_width=result.output_dims[0],
                        output_height=result.output_dims[1],
                        coverage_pct=result.coverage_pct,
                        inference_ms=result.inference_ms,
                        postprocess_ms=result.postprocess_ms,
                        total_ms=result.total_ms,
                        corner_method=result.corner_method,
                        out_of_frame_padded=result.out_of_frame_padded,
                        enhance_mode=cfg.enhance_mode,
                        image_size=cfg.image_size,
                        processed_at_utc=ts_utc,
                    )
                )
            except Exception as exc:
                quarantined_path = quarantine_dir / src_path.name
                shutil.copy2(src_path, quarantined_path)
                records.append(
                    BatchIngestionRecord(
                        record_id=record_id,
                        source_path=str(src_path),
                        source_filename=src_path.name,
                        source_sha256=src_hash,
                        output_path=None,
                        output_sha256=None,
                        status="quarantined",
                        error_reason=str(exc),
                        input_width=0,
                        input_height=0,
                        output_width=0,
                        output_height=0,
                        coverage_pct=0.0,
                        inference_ms=0.0,
                        postprocess_ms=0.0,
                        total_ms=0.0,
                        corner_method="none",
                        out_of_frame_padded=False,
                        enhance_mode=cfg.enhance_mode,
                        image_size=cfg.image_size,
                        processed_at_utc=ts_utc,
                    )
                )

        jsonl_path, csv_path = self._telemetry_sink.write_records(records, output_dir, resolved_run_id)

        successes = [r for r in records if r.status == "success"]
        quarantined_count = len(records) - len(successes)
        mean_inf = round(sum(r.inference_ms for r in successes) / len(successes), 2) if successes else 0.0
        mean_tot = round(sum(r.total_ms for r in successes) / len(successes), 2) if successes else 0.0
        mean_cov = round(sum(r.coverage_pct for r in successes) / len(successes), 2) if successes else 0.0

        return BatchIngestionSummary(
            run_id=resolved_run_id,
            total_discovered=len(candidates),
            succeeded=len(successes),
            quarantined=quarantined_count,
            mean_inference_ms=mean_inf,
            mean_total_ms=mean_tot,
            mean_coverage_pct=mean_cov,
            ledger_path=str(jsonl_path),
            csv_summary_path=str(csv_path),
            records=records,
        )
