"""Image encoding, EXIF-aware decoding, and diagnostic visualization adapters."""

from folio.infrastructure.imaging.codec import PillowImageCodec
from folio.infrastructure.imaging.visualizer import render_scan_visualizations

__all__ = ["PillowImageCodec", "render_scan_visualizations"]
