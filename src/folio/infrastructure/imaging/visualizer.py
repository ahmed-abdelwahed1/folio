"""Diagnostic visual rendering for binary masks, overlays, and quadrilateral corners."""

from __future__ import annotations

import cv2
import numpy as np


def render_scan_visualizations(
    original_rgb: np.ndarray,
    full_res_mask: np.ndarray,
    ordered_corners_orig: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate binary mask, emerald semantic overlay, and corner localization plots."""
    im_h, im_w = original_rgb.shape[:2]

    # 1. Monochrome binary mask (#FAFAFA foreground on #09090B canvas)
    mask_binary_rgb = np.full((im_h, im_w, 3), 9, dtype=np.uint8)
    mask_binary_rgb[full_res_mask > 0] = (250, 250, 250)

    # 2. Translucent emerald (#047857) semantic overlay + crisp boundary outline
    mask_overlay_rgb = original_rgb.copy()
    fg = full_res_mask > 0
    emerald = np.array([4, 120, 87], dtype=np.float32)
    mask_overlay_rgb[fg] = np.clip(
        0.62 * mask_overlay_rgb[fg].astype(np.float32) + 0.38 * emerald, 0, 255
    ).astype(np.uint8)
    mask_contours, _ = cv2.findContours(
        (fg.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    thickness = max(2, int(round(min(im_h, im_w) / 360)))
    cv2.drawContours(mask_overlay_rgb, mask_contours, -1, (255, 255, 255), thickness)

    # 3. Quadrilateral corner & edge diagnostic visualization
    contour_overlay_rgb = original_rgb.copy()
    poly_pts = np.array(ordered_corners_orig, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(
        contour_overlay_rgb,
        [poly_pts],
        isClosed=True,
        color=(4, 120, 87),
        thickness=max(3, thickness + 1),
    )

    labels = ("TL", "TR", "BR", "BL")
    radius = max(7, int(round(min(im_h, im_w) / 75)))
    font_scale = max(0.55, min(im_h, im_w) / 1400.0)
    for label, (cx, cy) in zip(labels, ordered_corners_orig):
        draw_x = int(np.clip(cx, radius + 2, im_w - radius - 2))
        draw_y = int(np.clip(cy, radius + 2, im_h - radius - 2))
        cv2.circle(contour_overlay_rgb, (draw_x, draw_y), radius + 2, (255, 255, 255), -1)
        cv2.circle(contour_overlay_rgb, (draw_x, draw_y), radius, (9, 9, 11), -1)
        cv2.putText(
            contour_overlay_rgb,
            label,
            (draw_x + radius + 4, draw_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (9, 9, 11),
            max(2, thickness),
            cv2.LINE_AA,
        )

    return mask_binary_rgb, mask_overlay_rgb, contour_overlay_rgb
