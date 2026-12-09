# Folio

**Semantic Document Segmentation, Perspective Rectification, and Batch Data Ingestion Engine**

Folio is an open-source computer vision and data engineering platform built with PyTorch DeepLabV3, OpenCV projective geometry, and FastAPI. Originally developed during university Computer Vision coursework and re-architected around Clean Architecture and production data engineering patterns, Folio transforms raw, skewed, or partially out-of-frame document photographs into rectified, audit-ready digital assets through both a stateless web workbench and a deterministic batch ETL CLI.

---

## Key Engineering Highlights

- **Clean Architecture & Dependency Inversion**: Strict separation between pure domain logic (`domain`), orchestration use cases (`application`), ML/storage adapters (`infrastructure`), dataset ETL pipelines (`data_pipeline`), and delivery layers (`interfaces`). Core geometry and use cases have zero framework coupling and can be tested independently with lightweight stubs.
- **Bronze-to-Gold Batch Ingestion ETL**: High-volume directory ingestion pipeline featuring SHA-256 input/output content lineage, EXIF-normalized decoding, minimum-coverage quality gates, dead-letter quarantine for corrupt or rejected files, and structured JSON Lines (`.jsonl`) plus CSV metadata ledgers.
- **Leakage-Verified Dataset Engineering**: Deterministic synthetic document-on-background compositing, automated five-rule dataset quality gates (referential integrity, decode health, dimension alignment, strict `{0, 255}` binary mask purity, coverage bounds), and document-disjoint train/validation splitting with zero-leakage post-condition assertions and SHA-256 manifests.
- **Out-of-Frame Corner Recovery**: Extended 2x-canvas Canny edge isolation, Douglas-Peucker quadrilateral fitting (`approxPolyDP`) with `minAreaRect` fallback, automatic zero-padding canvas expansion for clipped corners, and `INTER_LANCZOS4` homography rectification.
- **Stateless Web Workbench**: In-memory FastAPI serving with interactive visual inspection (Side-by-Side, Semantic Mask, Corners & Edges, 4-Stage Grid), live 5-stage pipeline telemetry, homography matrix inspection, and zero server-side file retention.

---

## System Architecture

### Clean Architecture & Dependency Flow

Dependencies point strictly inward toward `folio.domain`. Infrastructure adapters implement `typing.Protocol` ports defined in the domain layer, allowing seamless substitution of inference engines, image codecs, and telemetry sinks.

```mermaid
flowchart TB
    subgraph Interfaces ["Interfaces Layer (Delivery)"]
        HTTP["FastAPI HTTP Server\ninterfaces/http/"]
        CLI["Data Engineering CLI\ninterfaces/cli.py"]
        WEB["Stateless Web Workbench\nweb/"]
    end

    subgraph Application ["Application Layer (Use Cases)"]
        SCAN["ScanDocumentUseCase\napplication/scan_document.py"]
        BATCH["BatchIngestionPipeline\napplication/batch_ingest.py"]
    end

    subgraph Domain ["Domain Layer (Core Business Logic)"]
        ENT["Entities & Config\ndomain/entities.py"]
        GEO["Projective Geometry\ndomain/geometry.py"]
        ENH["Readability Filters\ndomain/enhancement.py"]
        PORTS["Abstract Ports (Protocols)\ndomain/ports.py"]
    end

    subgraph Infrastructure ["Infrastructure Layer (Adapters)"]
        PT["PyTorch DeepLabV3 Engine\ninfrastructure/pytorch/"]
        IMG["EXIF Codec & Visualizer\ninfrastructure/imaging/"]
        TEL["JSONL / CSV Telemetry Ledger\ninfrastructure/telemetry/"]
        CFG["Typed Env Settings\ninfrastructure/config.py"]
    end

    subgraph DataPipeline ["Data Engineering ETL Package"]
        SYN["Synthetic Compositor\ndata_pipeline/synthetic.py"]
        QG["Quality Validation Gates\ndata_pipeline/quality.py"]
        SPL["Leakage-Free Splitter\ndata_pipeline/splitter.py"]
        RSZ["Aspect-Ratio Resizer\ndata_pipeline/resizer.py"]
    end

    WEB --> HTTP
    HTTP --> SCAN
    CLI --> SCAN
    CLI --> BATCH
    CLI --> QG
    CLI --> SPL

    SCAN --> PORTS
    SCAN --> GEO
    SCAN --> ENH
    BATCH --> SCAN
    BATCH --> PORTS

    PT -. implements .-> PORTS
    IMG -. implements .-> PORTS
    TEL -. implements .-> PORTS
    HTTP --> CFG
    CLI --> CFG
    SYN --> QG
    QG --> SPL
    RSZ --> SPL
```

---

### Five-Stage Inference & Perspective Rectification Pipeline

```mermaid
flowchart LR
    S1["1. EXIF Decode &\nDataset Normalization\n(3 x 384 x 384)"] --> S2["2. DeepLabV3\nMobileNetV3-Large + ASPP\nBinary Segmentation"]
    S2 --> S3["3. 2x Extended Canvas\nCanny(225, 255) &\nElliptical Dilation"]
    S3 --> S4["4. Quad Fitting\napproxPolyDP / minAreaRect\n+ OOF Zero-Padding"]
    S4 --> S5["5. 3x3 Homography\nINTER_LANCZOS4 Warp\n+ CLAHE / Adaptive B&W"]
```

---

### Data Engineering ETL & Lineage Architecture

```mermaid
flowchart LR
    subgraph BatchETL ["Batch Document Ingestion (Online / Offline)"]
        B1["Bronze: Raw Photos"] --> B2["SHA-256 Hash &\nEXIF Decode"]
        B2 --> B3{"Codec Valid &\nCoverage Gate"}
        B3 -- "Pass" --> B4["Silver: Segment &\nPerspective Warp"]
        B4 --> B5["Gold: Rectified PNGs"]
        B3 -- "Fail" --> B6["Dead-Letter:\nquarantine/"]
        B5 --> B7["Telemetry Sink:\nJSONL Ledger + CSV"]
        B6 --> B7
    end

    subgraph DatasetETL ["Synthetic Training Dataset ETL"]
        D1["Source Docs &\nBackgrounds"] --> D2["Seeded Perspective\nCompositing"]
        D2 --> D3["5-Rule Quality Gate\n(Binary Purity & Alignment)"]
        D3 --> D4["Document-Disjoint\nTrain / Valid Split"]
        D4 --> D5["Zero-Leakage Check &\nmanifest.jsonl (SHA-256)"]
    end
```

---

## Repository Structure

```text
folio/
├── LICENSE                                 # MIT License
├── README.md                               # Architecture, pipeline diagrams, benchmarks, usage
├── pyproject.toml                          # Packaging metadata, CLI entrypoints, pytest config
├── requirements.txt                        # Core runtime and HTTP serving dependencies
├── requirements-dev.txt                    # Testing, synthetic ETL, and training dependencies
├── app.py                                  # Thin ASGI entrypoint (`python app.py` / `uvicorn app:app`)
├── src/
│   └── folio/
│       ├── __init__.py
│       ├── __main__.py                     # Enables `python -m folio`
│       ├── domain/                         # Framework-independent core
│       │   ├── entities.py                 # ScanConfig, ScanResult, DocumentGeometry, BatchIngestionRecord
│       │   ├── geometry.py                 # Corner ordering, approxPolyDP, OOF recovery, homography warp
│       │   ├── enhancement.py              # Original, CLAHE sharpening, and Gaussian adaptive B&W filters
│       │   └── ports.py                    # SegmentationEngine, ImageCodec, TelemetrySink protocols
│       ├── application/                    # Orchestration use cases
│       │   ├── scan_document.py            # Single-document 5-stage pipeline orchestration
│       │   └── batch_ingest.py             # Bronze-to-Gold batch ETL with quarantine and SHA-256 lineage
│       ├── infrastructure/                 # Concrete technical adapters
│       │   ├── config.py                   # Environment-configurable Settings dataclass
│       │   ├── pytorch/
│       │   │   ├── model_registry.py       # DeepLabV3 MobileNetV3-Large loader, cache, and stats
│       │   │   ├── segmenter.py            # PyTorchSegmentationEngine adapter
│       │   │   └── loss_metrics.py         # ComboSegmentationLoss (BCE + 1 - IoU) & IoU/Dice metrics
│       │   ├── imaging/
│       │   │   ├── codec.py                # EXIF-transposed Pillow/OpenCV image codec
│       │   │   └── visualizer.py           # Binary mask, emerald overlay, and corner plot renderer
│       │   └── telemetry/
│       │       └── ledger.py               # JSONL + CSV batch lineage ledger writer
│       ├── data_pipeline/                  # Reproducible ML dataset engineering ETL
│       │   ├── schemas.py                  # QualityIssue, DatasetQualityReport, DatasetManifestRecord
│       │   ├── quality.py                  # Automated 5-rule quality gates & zero-leakage validator
│       │   ├── synthetic.py                # Seeded perspective document-on-background compositor
│       │   ├── splitter.py                 # Document-disjoint train/valid splitter + SHA-256 manifest
│       │   └── resizer.py                  # Aspect-ratio-preserving image & binary mask resizer
│       └── interfaces/                     # Delivery mechanisms
│           ├── cli.py                      # Unified CLI (`serve`, `scan`, `batch-ingest`, `validate-dataset`, `split-dataset`)
│           └── http/
│               ├── app.py                  # FastAPI application factory
│               ├── routes.py               # `/`, `/health`, `/api/info`, `/api/scan`, `/api/source`
│               └── schemas.py              # Pydantic request/response contracts
├── web/                                    # Stateless HTML/CSS/JS workbench UI
├── docs/
│   └── DATA_PIPELINE.md                    # Detailed Data Engineering schemas and ETL procedures
├── notebooks/                              # Training & extraction experimentation notebooks
├── weights/                                # Pretrained DeepLabV3 MobileNetV3-Large weights (42.28 MB)
├── test_images/                            # Bundled evaluation fixtures (including out-of-frame corner case)
└── tests/                                  # Automated unit, ML, data engineering, API, and CLI test suites
```

---

## Model Specification & Evaluation Benchmarks

### Segmentation Backbone

| Property | Value |
| :--- | :--- |
| Architecture | PyTorch `DeepLabV3 MobileNetV3-Large` + ASPP Head |
| Parameters | `11.02M` (`11,024,236` parameters) |
| Checkpoint Size | `42.28 MB` (`weights/model_mbv3_iou_mix_2C049.pth`) |
| Classes | `2` (`0`: Background, `1`: Document) |
| Training Normalization | `mean = (0.4611, 0.4359, 0.3905)`, `std = (0.2193, 0.2150, 0.2109)` |
| Loss Function | `ComboSegmentationLoss = BCE(sigmoid(logits), y) + (1 - IoU)` |

### Bundled Fixture Results (CPU, `384x384` Inference)

| Sample Image | Input Resolution | Output Resolution | Coverage | Corner Method | Out-of-Frame Recovery |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `IMG-5896.jpg` | `4032 x 3024` | `3014 x 1785` | `38.06%` | `approxPolyDP` | No |
| `IMG-5897.jpg` | `4032 x 3024` | `2445 x 1949` | `36.13%` | `approxPolyDP` | No |
| `IMG-5898.jpg` | `4032 x 3024` | `2836 x 2315` | `52.37%` | `approxPolyDP` | No |
| `IMG_20220721_162757.jpg` | `2000 x 4000` | `1241 x 1815` | `26.70%` | `approxPolyDP` | Yes |
| `IMG_20220721_162811.jpg` | `3494 x 1990` | `2032 x 1091` | `29.20%` | `approxPolyDP` | No |
| `corner-outside-frame.jpg` | `1800 x 4000` | `1641 x 2157` | `43.68%` | `approxPolyDP` | Yes |

---

## Quick Start

### 1. Environment Setup

```bash
git clone https://github.com/ahmed-abdelwahed1/folio.git
cd folio
python -m venv .venv
```

Activate the virtual environment and install dependencies:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
pip install -e . --no-deps

# Linux / macOS
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

### 2. Launch the Stateless Web Workbench

```bash
python app.py
# or via CLI:
python -m folio serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser to upload documents, inspect semantic masks, corner geometry, 3x3 homography matrices, and 5-stage pipeline diagnostics.

### 3. Single-Document CLI Scan

```bash
python -m folio scan test_images/IMG-5896.jpg outputs/rectified.png --enhance clahe --image-size 384
```

### 4. Batch Document Ingestion ETL (Bronze -> Silver -> Gold)

```bash
python -m folio batch-ingest \
  --input-dir test_images \
  --output-dir outputs/batch_run \
  --enhance original \
  --image-size 384
```

Outputs rectified PNGs under `outputs/batch_run/rectified/`, dead-lettered inputs under `outputs/batch_run/quarantine/`, and structured JSONL + CSV lineage logs under `outputs/batch_run/metadata/`. See [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md) for the complete ledger schema and dataset ETL procedures.

### 5. Dataset Quality Validation & Leakage-Free Splitting

```bash
# Validate paired images and binary masks
python -m folio validate-dataset --images-dir data/raw/images --masks-dir data/raw/masks

# Partition into document-disjoint train/valid splits with SHA-256 manifest
python -m folio split-dataset \
  --images-dir data/raw/images \
  --masks-dir data/raw/masks \
  --output-dir data/prepared \
  --val-ratio 0.2 \
  --max-dim 480 \
  --seed 42
```

### 6. Run the Automated Test Suite

```bash
pytest -v
```

---

## HTTP API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the stateless single-page web workbench |
| `/health` | `GET` | Liveness check returning service status, device, model availability, and version |
| `/api/info` | `GET` | Returns system architecture layers, runtime device, and model metadata |
| `/api/scan` | `POST` | Multipart upload (`file`, `image_size`, `enhance_mode`, `buffer_px`) returning base64 stage images, corner coordinates, homography matrix, and latency telemetry |
| `/api/source` | `GET` | Returns curated source modules grouped by Clean Architecture layer |

### Configuration via Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `FOLIO_WEIGHTS_DIR` | `./weights` | Directory containing the DeepLabV3 `.pth` checkpoint |
| `FOLIO_WEB_DIR` | `./web` | Directory serving static workbench assets |
| `FOLIO_PREFER_CUDA` | `false` | Enable CUDA inference when a GPU is available |
| `FOLIO_MAX_UPLOAD_MB` | `20` | Maximum HTTP upload size in megabytes |

---

## Background & Attribution

Folio originated as a Computer Vision coursework project and was subsequently refactored into an open-source, Clean Architecture software and data engineering system. The PyTorch DeepLabV3 document segmentation formulation and synthetic dataset methodology are adapted from LearnOpenCV (`spmallick/learnopencv`): [Document-Scanner-Custom-Semantic-Segmentation-using-PyTorch-DeepLabV3](https://github.com/spmallick/learnopencv/tree/master/Document-Scanner-Custom-Semantic-Segmentation-using-PyTorch-DeepLabV3).

---

## Author

**Ahmed Shehata Said Abdelwahed**  
GitHub: [ahmed-abdelwahed1](https://github.com/ahmed-abdelwahed1)

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
