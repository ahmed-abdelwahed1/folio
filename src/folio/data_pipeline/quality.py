"""Automated data quality validation gates for segmentation datasets.

Enforces schema and integrity invariants before training or promotion:
1. 1-to-1 filename alignment between images and masks.
2. Valid image/mask decoding and identical spatial `(H, W)` dimensions.
3. Strict binary mask purity (unique pixel values subset of `{0, 255}`).
4. Non-degenerate foreground coverage ratio bounds.
5. Zero document-group leakage across train and validation splits.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from folio.data_pipeline.schemas import DatasetQualityReport, QualityIssue

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_DOC_GROUP_RE = re.compile(r"^(?P<group>.+?)_bck_\d+$")


def extract_document_group(filename: str) -> str:
    """Extract canonical source document identifier from a composite filename.

    For filenames like `0012_bck_03.png`, returns `0012`. Otherwise returns stem.
    """
    stem = Path(filename).stem
    match = _DOC_GROUP_RE.match(stem)
    return match.group("group") if match else stem


def validate_dataset_pair_directory(
    images_dir: Path,
    masks_dir: Path,
    min_fg_ratio: float = 0.01,
    max_fg_ratio: float = 0.99,
) -> DatasetQualityReport:
    """Validate paired image and binary mask directories against quality gates."""
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    image_files = {
        p.name: p for p in sorted(images_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    mask_files = {
        p.name: p for p in sorted(masks_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }

    issues: list[QualityIssue] = []

    for missing_mask in sorted(set(image_files) - set(mask_files)):
        issues.append(QualityIssue(missing_mask, "missing_mask", "Image has no matching mask file."))
    for orphan_mask in sorted(set(mask_files) - set(image_files)):
        issues.append(QualityIssue(orphan_mask, "orphan_mask", "Mask has no matching image file."))

    common_names = sorted(set(image_files) & set(mask_files))
    valid_pairs = 0

    for name in common_names:
        img = cv2.imread(str(image_files[name]), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(mask_files[name]), cv2.IMREAD_GRAYSCALE)

        if img is None:
            issues.append(QualityIssue(name, "unreadable_image", "cv2.imread returned None for image."))
            continue
        if msk is None:
            issues.append(QualityIssue(name, "unreadable_mask", "cv2.imread returned None for mask."))
            continue

        if img.shape[:2] != msk.shape[:2]:
            issues.append(
                QualityIssue(
                    name,
                    "dimension_mismatch",
                    f"Image shape {img.shape[:2]} != mask shape {msk.shape[:2]}.",
                )
            )
            continue

        unique_vals = set(np.unique(msk).tolist())
        if not unique_vals.issubset({0, 255}):
            issues.append(
                QualityIssue(
                    name,
                    "non_binary_mask",
                    f"Mask contains non-binary pixel values: {sorted(unique_vals)[:10]}",
                )
            )
            continue

        fg_ratio = float((msk > 0).mean())
        if not (min_fg_ratio <= fg_ratio <= max_fg_ratio):
            issues.append(
                QualityIssue(
                    name,
                    "coverage_out_of_bounds",
                    f"Foreground ratio {fg_ratio:.4f} outside [{min_fg_ratio}, {max_fg_ratio}].",
                )
            )
            continue

        valid_pairs += 1

    return DatasetQualityReport(
        images_dir=str(images_dir),
        masks_dir=str(masks_dir),
        total_images=len(image_files),
        total_masks=len(mask_files),
        valid_pairs=valid_pairs,
        passed=len(issues) == 0 and valid_pairs > 0,
        issues=issues,
    )


def validate_split_no_leakage(
    train_images_dir: Path,
    valid_images_dir: Path,
) -> tuple[bool, list[str]]:
    """Verify zero overlapping source document groups between train and validation splits."""
    train_groups = {
        extract_document_group(p.name)
        for p in train_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    valid_groups = {
        extract_document_group(p.name)
        for p in valid_images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    overlap = sorted(train_groups & valid_groups)
    return len(overlap) == 0, overlap
