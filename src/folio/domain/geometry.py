"""Pure projective geometry, contour fitting, and out-of-frame recovery logic."""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from folio.domain.entities import DocumentGeometry


def order_points(pts: Iterable[Iterable[float]]) -> list[list[int]]:
    """Order 4 corner coordinates deterministically as `[TL, TR, BR, BL]`."""
    pts_arr = np.array(list(pts), dtype=np.float32)
    if pts_arr.shape != (4, 2):
        raise ValueError(f"Expected 4 2D corner points, got shape {pts_arr.shape}.")

    rect = np.zeros((4, 2), dtype=np.float32)

    coord_sum = pts_arr.sum(axis=1)
    rect[0] = pts_arr[np.argmin(coord_sum)]
    rect[2] = pts_arr[np.argmax(coord_sum)]

    coord_diff = np.diff(pts_arr, axis=1)
    rect[1] = pts_arr[np.argmin(coord_diff)]
    rect[3] = pts_arr[np.argmax(coord_diff)]

    return rect.astype(int).tolist()


def find_dest(pts: list[list[int]]) -> list[list[int]]:
    """Compute target rectangular canvas corners preserving maximum edge lengths."""
    tl, tr, br, bl = pts
    width_a = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    width_b = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    max_width = max(int(width_a), int(width_b), 1)

    height_a = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    height_b = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    max_height = max(int(height_a), int(height_b), 1)

    destination_corners = [
        [0, 0],
        [max_width, 0],
        [max_width, max_height],
        [0, max_height],
    ]
    return order_points(destination_corners)


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute foreground Intersection-over-Union between two binary masks."""
    a = mask_a > 0
    b = mask_b > 0
    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def extract_quad_corners(page_contour: np.ndarray) -> tuple[np.ndarray, str]:
    """Fit a 4-point polygon to the largest contour, falling back to minAreaRect."""
    arc_len = cv2.arcLength(page_contour, True)
    for factor in (0.02, 0.015, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08):
        approx = cv2.approxPolyDP(page_contour, factor * arc_len, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32), "approxPolyDP"

    rect = cv2.minAreaRect(page_contour)
    box = cv2.boxPoints(rect)
    return box.astype(np.float32), "minAreaRect"


def rectify_document(
    image_rgb: np.ndarray,
    mask_small: np.ndarray,
    image_size: int = 384,
    buffer_px: int = 10,
) -> tuple[np.ndarray, DocumentGeometry]:
    """Extract document boundaries from a binary mask and apply perspective rectification.

    Handles extended-canvas Canny edge isolation, Douglas-Peucker quadrilateral fitting,
    out-of-frame corner recovery via zero-padding, and Lanczos-4 homography warping.
    """
    im_h, im_w, channels = image_rgb.shape
    half = image_size // 2
    scale_x = im_w / float(image_size)
    scale_y = im_h / float(image_size)

    r_h, r_w = mask_small.shape
    extended_mask = np.zeros((image_size + r_h, image_size + r_w), dtype=np.uint8)
    extended_mask[half : half + image_size, half : half + image_size] = mask_small * 255

    canny = cv2.Canny(extended_mask, 225, 255)
    canny = cv2.dilate(canny, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(canny, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)

    if not contours:
        corners = np.array(
            [[0, 0], [im_w - 1, 0], [im_w - 1, im_h - 1], [0, im_h - 1]],
            dtype=np.float32,
        )
        corner_method = "fallback_frame"
    else:
        page = max(contours, key=cv2.contourArea)
        corners_ext, corner_method = extract_quad_corners(page)
        corners = corners_ext.copy()
        corners[:, 0] = (corners[:, 0] - half) * scale_x
        corners[:, 1] = (corners[:, 1] - half) * scale_y

    ordered_orig = order_points(corners.tolist())

    work_image = image_rgb
    work_corners = np.array(ordered_orig, dtype=np.float32)
    out_of_frame_padded = False

    if not (np.all(work_corners.min(axis=0) >= (0, 0)) and np.all(work_corners.max(axis=0) <= (im_w, im_h))):
        out_of_frame_padded = True
        rect = cv2.minAreaRect(work_corners.reshape((-1, 1, 2)))
        box_corners = np.int32(cv2.boxPoints(rect))

        box_x_min = int(np.min(box_corners[:, 0]))
        box_x_max = int(np.max(box_corners[:, 0]))
        box_y_min = int(np.min(box_corners[:, 1]))
        box_y_max = int(np.max(box_corners[:, 1]))

        left_pad = abs(box_x_min) + buffer_px if box_x_min <= 0 else 0
        right_pad = (box_x_max - im_w) + buffer_px if box_x_max >= im_w else 0
        top_pad = abs(box_y_min) + buffer_px if box_y_min <= 0 else 0
        bottom_pad = (box_y_max - im_h) + buffer_px if box_y_max >= im_h else 0

        image_extended = np.zeros(
            (top_pad + bottom_pad + im_h, left_pad + right_pad + im_w, channels),
            dtype=image_rgb.dtype,
        )
        image_extended[top_pad : top_pad + im_h, left_pad : left_pad + im_w, :] = image_rgb

        box_corners[:, 0] += left_pad
        box_corners[:, 1] += top_pad

        work_image = image_extended
        work_corners = box_corners.astype(np.float32)

    src_ordered = order_points(work_corners.tolist())
    dst_ordered = find_dest(src_ordered)

    homography = cv2.getPerspectiveTransform(
        np.array(src_ordered, dtype=np.float32),
        np.array(dst_ordered, dtype=np.float32),
    )

    out_w = int(dst_ordered[2][0])
    out_h = int(dst_ordered[2][1])
    warped = cv2.warpPerspective(work_image, homography, (out_w, out_h), flags=cv2.INTER_LANCZOS4)
    warped = np.clip(warped, 0, 255).astype(np.uint8)

    geometry = DocumentGeometry(
        input_dims=(im_w, im_h),
        output_dims=(out_w, out_h),
        original_corners=ordered_orig,
        src_corners=src_ordered,
        dst_corners=dst_ordered,
        homography_matrix=[[round(float(v), 6) for v in row] for row in homography.tolist()],
        out_of_frame_padded=out_of_frame_padded,
        corner_method=corner_method,
    )
    return warped, geometry
