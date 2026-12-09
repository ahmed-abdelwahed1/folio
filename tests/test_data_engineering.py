"""Data Engineering tests: batch ingestion ETL, quality gates, synthetic ETL, and leakage-free splitting."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from folio.application.batch_ingest import BatchIngestionPipeline
from folio.application.scan_document import ScanDocumentUseCase
from folio.data_pipeline.quality import (
    extract_document_group,
    validate_dataset_pair_directory,
    validate_split_no_leakage,
)
from folio.data_pipeline.resizer import resize_directory
from folio.data_pipeline.splitter import split_document_dataset
from folio.data_pipeline.synthetic import SyntheticConfig, generate_synthetic_dataset
from folio.domain.entities import ModelMetadata, ScanConfig
from folio.infrastructure.imaging.codec import PillowImageCodec
from folio.infrastructure.imaging.visualizer import render_scan_visualizations
from folio.infrastructure.telemetry.ledger import FileTelemetryLedger


class _StubSegmentationEngine:
    """Fast deterministic SegmentationEngine stub for isolated ETL testing."""

    @property
    def device_name(self) -> str:
        return "cpu"

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            key="stub",
            label="Stub Engine",
            short_label="Stub",
            architecture="Stub",
            description="Deterministic rectangle mask stub",
            checkpoint="stub.pth",
            available=True,
            weight_size_mb=0.0,
            total_params=0,
            total_params_millions=0.0,
        )

    def segment(self, image_rgb: np.ndarray, image_size: int = 384) -> tuple[np.ndarray, float]:
        mask = np.zeros((image_size, image_size), dtype=np.uint8)
        margin = image_size // 6
        mask[margin : image_size - margin, margin : image_size - margin] = 1
        return mask, 1.25


def _write_sample_pair(img_dir: Path, msk_dir: Path, name: str, shape: tuple[int, int] = (200, 160)) -> None:
    h, w = shape
    img = np.full((h, w, 3), 180, dtype=np.uint8)
    msk = np.zeros((h, w), dtype=np.uint8)
    msk[30 : h - 30, 20 : w - 20] = 255
    cv2.imwrite(str(img_dir / name), img)
    cv2.imwrite(str(msk_dir / name), msk)


def test_batch_ingestion_pipeline_with_quarantine_and_lineage(tmp_path: Path) -> None:
    in_dir = tmp_path / "bronze_raw"
    out_dir = tmp_path / "gold_out"
    in_dir.mkdir()

    # Valid synthetic document image
    valid_img = np.full((300, 240, 3), 230, dtype=np.uint8)
    cv2.imwrite(str(in_dir / "doc_valid.png"), valid_img)

    # Corrupt image file to trigger dead-letter quarantine
    (in_dir / "doc_corrupt.jpg").write_bytes(b"not-a-valid-jpeg-payload")

    use_case = ScanDocumentUseCase(engine=_StubSegmentationEngine(), visualizer=render_scan_visualizations)
    pipeline = BatchIngestionPipeline(
        scan_use_case=use_case,
        codec=PillowImageCodec(),
        telemetry_sink=FileTelemetryLedger(),
    )

    summary = pipeline.run(
        input_dir=in_dir,
        output_dir=out_dir,
        config=ScanConfig(image_size=384, enhance_mode="clahe", buffer_px=10),
        run_id="test_run_01",
    )

    assert summary.total_discovered == 2
    assert summary.succeeded == 1
    assert summary.quarantined == 1
    assert (out_dir / "rectified" / "doc_valid_rectified.png").is_file()
    assert (out_dir / "quarantine" / "doc_corrupt.jpg").is_file()

    jsonl_lines = Path(summary.ledger_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 2
    parsed = [json.loads(line) for line in jsonl_lines]
    statuses = {row["source_filename"]: row["status"] for row in parsed}
    assert statuses == {"doc_valid.png": "success", "doc_corrupt.jpg": "quarantined"}
    assert all(len(row["source_sha256"]) == 64 for row in parsed)

    with Path(summary.csv_summary_path).open("r", encoding="utf-8") as cf:
        csv_rows = list(csv.DictReader(cf))
    assert len(csv_rows) == 2


def test_dataset_quality_validation_gates(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    msk_dir = tmp_path / "masks"
    img_dir.mkdir()
    msk_dir.mkdir()

    _write_sample_pair(img_dir, msk_dir, "0001_bck_00.png")
    _write_sample_pair(img_dir, msk_dir, "0002_bck_00.png")

    good_report = validate_dataset_pair_directory(img_dir, msk_dir)
    assert good_report.passed is True
    assert good_report.valid_pairs == 2
    assert good_report.issues == []

    # Inject a non-binary mask (contains gray value 128) and verify quality gate rejects it
    bad_msk = np.full((200, 160), 128, dtype=np.uint8)
    cv2.imwrite(str(msk_dir / "0002_bck_00.png"), bad_msk)

    bad_report = validate_dataset_pair_directory(img_dir, msk_dir)
    assert bad_report.passed is False
    assert any(issue.rule == "non_binary_mask" for issue in bad_report.issues)


def test_document_disjoint_split_and_manifest_lineage(tmp_path: Path) -> None:
    img_dir = tmp_path / "raw" / "images"
    msk_dir = tmp_path / "raw" / "masks"
    out_dir = tmp_path / "split_out"
    img_dir.mkdir(parents=True)
    msk_dir.mkdir(parents=True)

    # 5 documents x 3 background composites = 15 samples
    for doc_id in range(5):
        for bck_id in range(3):
            _write_sample_pair(img_dir, msk_dir, f"{doc_id:04d}_bck_{bck_id:02d}.png", shape=(600, 400))

    assert extract_document_group("0003_bck_02.png") == "0003"

    summary = split_document_dataset(
        images_dir=img_dir,
        masks_dir=msk_dir,
        output_dir=out_dir,
        val_ratio=0.2,
        max_dim=480,
        seed=42,
    )

    assert summary.document_groups == 5
    assert summary.train_count + summary.valid_count == 15
    assert summary.leakage_verified_zero is True

    no_leakage, overlap = validate_split_no_leakage(
        out_dir / "train" / "images",
        out_dir / "valid" / "images",
    )
    assert no_leakage is True
    assert overlap == []

    manifest_rows = [
        json.loads(line)
        for line in Path(summary.manifest_path).read_text(encoding="utf-8").strip().splitlines()
    ]
    assert len(manifest_rows) == 15
    assert all(max(r["width"], r["height"]) <= 480 for r in manifest_rows)
    assert all(len(r["image_sha256"]) == 64 for r in manifest_rows)


def test_synthetic_generator_and_resizer(tmp_path: Path) -> None:
    docs_img = tmp_path / "docs_img"
    docs_msk = tmp_path / "docs_msk"
    bcks = tmp_path / "bcks"
    synth_out = tmp_path / "synth"
    resized_out = tmp_path / "resized"

    for d in (docs_img, docs_msk, bcks):
        d.mkdir()

    _write_sample_pair(docs_img, docs_msk, "doc_a.png", shape=(160, 120))
    for i in range(2):
        bg = np.full((240, 240, 3), 60 + i * 30, dtype=np.uint8)
        cv2.imwrite(str(bcks / f"bg_{i}.png"), bg)

    written = generate_synthetic_dataset(
        doc_images_dir=docs_img,
        doc_masks_dir=docs_msk,
        backgrounds_dir=bcks,
        output_dir=synth_out,
        config=SyntheticConfig(backgrounds_per_doc=2, seed=7),
    )
    assert written == 2

    quality = validate_dataset_pair_directory(synth_out / "images", synth_out / "masks")
    assert quality.passed is True

    count = resize_directory(synth_out / "masks", resized_out, max_dim=128, is_mask=True, workers=1)
    assert count == 2
