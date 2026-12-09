"""Typed data contracts for dataset ETL manifests, splits, and quality reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class QualityIssue:
    """Single data quality violation discovered during dataset validation."""

    filename: str
    rule: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "filename": self.filename,
            "rule": self.rule,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class DatasetQualityReport:
    """Summary of automated data quality checks across a paired image/mask dataset."""

    images_dir: str
    masks_dir: str
    total_images: int
    total_masks: int
    valid_pairs: int
    passed: bool
    issues: list[QualityIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "images_dir": self.images_dir,
            "masks_dir": self.masks_dir,
            "total_images": self.total_images,
            "total_masks": self.total_masks,
            "valid_pairs": self.valid_pairs,
            "passed": self.passed,
            "issue_count": len(self.issues),
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True)
class DatasetManifestRecord:
    """Lineage record describing a single sample in a train or validation split."""

    sample_id: str
    document_group: str
    split: Literal["train", "valid"]
    image_relpath: str
    mask_relpath: str
    image_sha256: str
    mask_sha256: str
    width: int
    height: int
    foreground_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "document_group": self.document_group,
            "split": self.split,
            "image_relpath": self.image_relpath,
            "mask_relpath": self.mask_relpath,
            "image_sha256": self.image_sha256,
            "mask_sha256": self.mask_sha256,
            "width": self.width,
            "height": self.height,
            "foreground_ratio": self.foreground_ratio,
        }


@dataclass(frozen=True)
class SplitSummary:
    """Aggregate report emitted after executing a document-disjoint train/val split."""

    train_count: int
    valid_count: int
    document_groups: int
    leakage_verified_zero: bool
    manifest_path: str
    seed: int
