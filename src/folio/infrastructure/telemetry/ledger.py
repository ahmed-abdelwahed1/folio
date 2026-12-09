"""JSONL and CSV lineage ledger writer implementing the `TelemetrySink` port."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from folio.domain.entities import BatchIngestionRecord

LEDGER_COLUMNS: tuple[str, ...] = (
    "record_id",
    "source_path",
    "source_filename",
    "source_sha256",
    "output_path",
    "output_sha256",
    "status",
    "error_reason",
    "input_width",
    "input_height",
    "output_width",
    "output_height",
    "coverage_pct",
    "inference_ms",
    "postprocess_ms",
    "total_ms",
    "corner_method",
    "out_of_frame_padded",
    "enhance_mode",
    "image_size",
    "processed_at_utc",
)


class FileTelemetryLedger:
    """Persists batch ETL lineage records into JSON Lines and flat CSV tables."""

    def write_records(
        self,
        records: list[BatchIngestionRecord],
        output_dir: Path,
        run_id: str,
    ) -> tuple[Path, Path]:
        metadata_dir = output_dir / "metadata"
        metadata_dir.mkdir(parents=True, exist_ok=True)

        jsonl_path = metadata_dir / f"ingestion_ledger_{run_id}.jsonl"
        csv_path = metadata_dir / f"ingestion_summary_{run_id}.csv"

        with jsonl_path.open("w", encoding="utf-8") as jf:
            for record in records:
                jf.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        with csv_path.open("w", encoding="utf-8", newline="") as cf:
            writer = csv.DictWriter(cf, fieldnames=list(LEDGER_COLUMNS))
            writer.writeheader()
            for record in records:
                writer.writerow(record.to_dict())

        return jsonl_path, csv_path
