"""EXIF-safe image codec implementing the domain `ImageCodec` port."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


class PillowImageCodec:
    """In-memory and filesystem RGB image codec using Pillow and OpenCV."""

    def decode_bytes(self, raw_bytes: bytes) -> np.ndarray:
        """Decode raw bytes into an EXIF-transposed HxWx3 RGB uint8 numpy array."""
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
                return np.asarray(pil_img, dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"Unable to decode image bytes: {exc}") from exc

    def encode_data_uri(
        self,
        image_rgb: np.ndarray,
        ext: str = "png",
        max_side: int | None = None,
    ) -> str:
        """Encode an HxWx3 RGB numpy array into a base64 data URI."""
        img = image_rgb
        if max_side is not None and max(img.shape[:2]) > max_side:
            h, w = img.shape[:2]
            scale = max_side / float(max(h, w))
            img = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        pil_img = Image.fromarray(img)
        buf = io.BytesIO()
        if ext.lower() in ("jpg", "jpeg"):
            pil_img.save(buf, format="JPEG", quality=88, optimize=True)
            mime = "image/jpeg"
        else:
            pil_img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def save_rgb(self, image_rgb: np.ndarray, path: Path) -> bytes:
        """Write an RGB image to disk and return the encoded bytes for checksumming."""
        path.parent.mkdir(parents=True, exist_ok=True)
        pil_img = Image.fromarray(image_rgb)
        buf = io.BytesIO()
        ext = path.suffix.lower()
        if ext in (".jpg", ".jpeg"):
            pil_img.save(buf, format="JPEG", quality=92, optimize=True)
        else:
            pil_img.save(buf, format="PNG", optimize=True)
        encoded = buf.getvalue()
        path.write_bytes(encoded)
        return encoded
