"""Integration tests for FastAPI HTTP endpoints, UI privacy, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app import app
from folio.interfaces.cli import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES_DIR = PROJECT_ROOT / "test_images"

FORBIDDEN_UI_MARKERS = [
    "Academic Info",
    "Team Roster",
    "Team Leader",
    "Student Full Name",
    "team-tbody",
    "panel-academic",
]


def test_http_endpoints_and_ui_privacy() -> None:
    client = TestClient(app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Folio" in root_resp.text
    assert "Architecture &amp; Source" in root_resp.text
    for marker in FORBIDDEN_UI_MARKERS:
        assert marker.lower() not in root_resp.text.lower(), f"Found legacy UI marker '{marker}'!"

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health = health_resp.json()
    assert health["status"] == "ok"
    assert health["model_available"] is True

    info_resp = client.get("/api/info")
    assert info_resp.status_code == 200
    info = info_resp.json()
    assert "team" not in info
    assert "project" not in info
    assert info["system"]["name"] == "Folio"
    assert len(info["system"]["pipeline_layers"]) == 5
    assert info["model"]["key"] == "mbv3"

    assert client.post("/api/scan", data={"image_size": "384"}).status_code == 422

    sample_bytes = (TEST_IMAGES_DIR / "IMG-5896.jpg").read_bytes()
    upload_resp = client.post(
        "/api/scan",
        files={"file": ("uploaded_doc.jpg", sample_bytes, "image/jpeg")},
        data={"image_size": "384", "enhance_mode": "clahe", "buffer_px": "10"},
    )
    assert upload_resp.status_code == 200
    scan_json = upload_resp.json()
    assert scan_json["source_name"] == "uploaded_doc.jpg"
    assert scan_json["backbone"] == "mbv3"
    assert scan_json["images"]["scanned"].startswith("data:image/png;base64,")
    assert len(scan_json["src_corners"]) == 4

    bad_resp = client.post(
        "/api/scan",
        files={"file": ("malware.exe", b"notanimage", "application/octet-stream")},
        data={"image_size": "384"},
    )
    assert bad_resp.status_code == 400

    src_resp = client.get("/api/source")
    assert src_resp.status_code == 200
    src_data = src_resp.json()
    assert src_data["file_count"] >= 8


def test_cli_single_scan_command(tmp_path: Path, capsys) -> None:
    out_file = tmp_path / "rectified_sample.png"
    exit_code = cli_main(
        [
            "scan",
            str(TEST_IMAGES_DIR / "IMG-5896.jpg"),
            str(out_file),
            "--enhance",
            "clahe",
        ]
    )
    assert exit_code == 0
    assert out_file.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["coverage_pct"] > 5.0
    assert payload["output_dims"][0] > 100
