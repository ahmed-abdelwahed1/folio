"""Centralized, environment-configurable runtime settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    """Application runtime paths and validation limits."""

    project_root: Path = PROJECT_ROOT
    weights_dir: Path = PROJECT_ROOT / "weights"
    web_dir: Path = PROJECT_ROOT / "web"
    default_backbone: str = "mbv3"
    prefer_cuda: bool = False
    max_upload_bytes: int = 20 * 1024 * 1024
    allowed_extensions: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})

    @classmethod
    def from_env(cls) -> Settings:
        """Load settings with optional environment variable overrides."""
        root = Path(os.getenv("FOLIO_PROJECT_ROOT", str(PROJECT_ROOT))).resolve()
        weights = Path(os.getenv("FOLIO_WEIGHTS_DIR", str(root / "weights"))).resolve()
        web = Path(os.getenv("FOLIO_WEB_DIR", str(root / "web"))).resolve()
        prefer_cuda = os.getenv("FOLIO_PREFER_CUDA", "false").lower() in ("1", "true", "yes")
        max_mb = int(os.getenv("FOLIO_MAX_UPLOAD_MB", "20"))
        return cls(
            project_root=root,
            weights_dir=weights,
            web_dir=web,
            prefer_cuda=prefer_cuda,
            max_upload_bytes=max_mb * 1024 * 1024,
        )
