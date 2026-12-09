"""Thin ASGI entrypoint for Folio — Semantic Document Scanner & Data Ingestion Engine.

Run locally with:
    python app.py
or:
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path

import uvicorn

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from folio.interfaces.http.app import create_app  # noqa: E402

app = create_app()

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
