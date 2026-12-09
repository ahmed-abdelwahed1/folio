"""Post-rectification image readability enhancements."""

from __future__ import annotations

import cv2
import numpy as np

VALID_ENHANCEMENT_MODES: tuple[str, ...] = ("original", "clahe", "bw_adaptive")


def apply_document_enhancement(image_rgb: np.ndarray, mode: str = "original") -> np.ndarray:
    """Apply readability enhancement to a perspective-rectified RGB document image."""
    if mode == "original":
        return image_rgb

    if mode == "clahe":
        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l_chan)
        merged = cv2.merge((l_enhanced, a_chan, b_chan))
        enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
        blurred = cv2.GaussianBlur(enhanced_rgb, (0, 0), sigmaX=1.2)
        sharpened = cv2.addWeighted(enhanced_rgb, 1.35, blurred, -0.35, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    if mode == "bw_adaptive":
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            10,
        )
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

    raise ValueError(
        f"Unsupported enhancement mode '{mode}'. Use one of {VALID_ENHANCEMENT_MODES}."
    )
