# Folio Data Engineering & ETL Pipeline Guide

This document describes the reproducible data pipelines implemented in `src/folio/application/batch_ingest.py` and `src/folio/data_pipeline/`.

## 1. Batch Document Ingestion Pipeline (Bronze -> Silver -> Gold)

Folio implements an idempotent batch ingestion workflow designed for unstructured document digitization workloads.

```mermaid
flowchart LR
    A["Bronze Layer\nRaw Image Directory"] --> B["Extract & Checksum\nSHA-256 + EXIF Decode"]
    B --> C{"Valid Image & \nCoverage >= Gate?"}
    C -- "Yes" --> D["Silver Layer\nDeepLabV3 + Homography Warp"]
    D --> E["Gold Layer\nrectified/*.png"]
    C -- "No" --> F["Dead-Letter Store\nquarantine/*"]
    E --> G["Lineage & Telemetry\nJSONL Ledger + CSV Summary"]
    F --> G
```

### Output Directory Topology

Running `python -m folio batch-ingest --input-dir <raw> --output-dir <out>` produces:

```text
<out>/
├── rectified/                              # Gold-layer perspective-rectified PNGs
├── quarantine/                             # Dead-letter copies of corrupt or low-coverage inputs
└── metadata/
    ├── ingestion_ledger_<run_id>.jsonl     # Structured per-document JSON Lines lineage log
    └── ingestion_summary_<run_id>.csv      # Flat tabular summary for BI / warehouse loading
```

### Lineage Ledger Schema

Every processed artifact emits a deterministic record containing both cryptographic lineage and geometric/latency telemetry:

| Column | Type | Description |
| :--- | :--- | :--- |
| `record_id` | string | Unique per-run sequential identifier (`<run_id>-0001`) |
| `source_path` | string | Absolute or relative path to the raw Bronze image |
| `source_filename` | string | Original filename |
| `source_sha256` | string | 64-character SHA-256 digest of input bytes |
| `output_path` | string or null | Path to the Gold rectified image (null if quarantined) |
| `output_sha256` | string or null | 64-character SHA-256 digest of output bytes |
| `status` | enum | `success` or `quarantined` |
| `error_reason` | string or null | Decode error or quality-gate failure message |
| `input_width`, `input_height` | int | Decoded source pixel dimensions |
| `output_width`, `output_height` | int | Rectified document pixel dimensions |
| `coverage_pct` | float | Foreground document mask percentage |
| `inference_ms`, `postprocess_ms`, `total_ms` | float | Stage latency telemetry in milliseconds |
| `corner_method` | string | `approxPolyDP`, `minAreaRect`, or `fallback_frame` |
| `out_of_frame_padded` | bool | Whether zero-padding recovery was triggered |
| `enhance_mode` | string | Applied readability mode (`original`, `clahe`, `bw_adaptive`) |
| `image_size` | int | DeepLabV3 square input resolution (`384` or `512`) |
| `processed_at_utc` | string | ISO-8601 UTC timestamp |

---

## 2. Synthetic Training Dataset ETL & Quality Gates

The `folio.data_pipeline` package provides deterministic dataset preparation and automated validation before model training.

### Stage 1: Synthetic Compositing (`folio.data_pipeline.synthetic`)

- Applies identical seeded perspective transformations (`distortion_scale=0.55`) to source documents and their binary foreground masks using nearest-neighbor interpolation so mask edges stay strictly binary.
- Composites each warped document onto `N` randomly sampled background surfaces (`backgrounds_per_doc=6` by default) using canonical naming (`<doc_id>_bck_<idx>.png`).

### Stage 2: Automated Data Quality Gates (`folio.data_pipeline.quality`)

Before splitting or training, `validate_dataset_pair_directory` enforces five invariants:

1. **Referential Integrity**: 1-to-1 filename alignment between `images/` and `masks/` (flags missing or orphan files).
2. **Codec Readability**: Every image and mask must decode without errors.
3. **Spatial Alignment**: Image `(H, W)` must strictly match mask `(H, W)`.
4. **Binary Mask Purity**: Unique mask pixel values must be a subset of `{0, 255}` (prevents anti-aliasing or JPEG compression corruption).
5. **Coverage Bounds**: Foreground pixel ratio must fall within `[min_fg_ratio, max_fg_ratio]` (default `[0.01, 0.99]`).

CLI execution:

```bash
python -m folio validate-dataset --images-dir data/raw/images --masks-dir data/raw/masks
```

### Stage 3: Leakage-Free Document-Disjoint Splitting (`folio.data_pipeline.splitter`)

A common failure mode in synthetic computer vision pipelines is splitting composites randomly at the file level, which places different background composites of the same document in both `train/` and `valid/`.

`split_document_dataset` prevents this by:

1. Extracting the canonical `document_group` identifier from each filename (`0012_bck_03.png` -> `0012`).
2. Shuffling and partitioning exclusively at the `document_group` level with a deterministic seed.
3. Resizing images with `INTER_AREA` and masks with `INTER_NEAREST` to preserve binary purity.
4. Running `validate_split_no_leakage` as a post-condition assertion verifying zero group overlap.
5. Writing `manifest.jsonl` containing `sample_id`, `document_group`, `split`, relative paths, SHA-256 digests, dimensions, and `foreground_ratio`.

CLI execution:

```bash
python -m folio split-dataset \
  --images-dir data/raw/images \
  --masks-dir data/raw/masks \
  --output-dir data/prepared \
  --val-ratio 0.2 \
  --max-dim 480 \
  --seed 42
```

### Stage 4: Model Training (`notebooks/Custom_training_deeplabv3_mbv3.ipynb`)

- Architecture: `DeepLabV3 MobileNetV3-Large` (`2` classes: background, document)
- Input normalization: `mean=(0.4611, 0.4359, 0.3905)`, `std=(0.2193, 0.2150, 0.2109)`
- Objective: `ComboSegmentationLoss = BCE(sigmoid(logits), targets) + (1 - IoU)`
- Optimizer: Adam (`lr=1e-4`)
