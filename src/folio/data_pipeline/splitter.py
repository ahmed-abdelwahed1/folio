"""Document-disjoint Train/Validation dataset splitter with SHA-256 manifest lineage.

Groups synthetic composites by their canonical source document identifier so that no
document appears in both training and validation partitions, eliminating data leakage.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import cv2

from folio.data_pipeline.quality import (
    IMAGE_EXTENSIONS,
    extract_document_group,
    validate_split_no_leakage,
)
from folio.data_pipeline.resizer import resize_with_aspect_ratio
from folio.data_pipeline.schemas import DatasetManifestRecord, SplitSummary


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_document_dataset(
    images_dir: Path,
    masks_dir: Path,
    output_dir: Path,
    val_ratio: float = 0.2,
    max_dim: int = 480,
    seed: int = 42,
) -> SplitSummary:
    """Partition paired images and masks into document-disjoint train and validation splits."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}.")
    if not images_dir.is_dir() or not masks_dir.is_dir():
        raise FileNotFoundError("Both images_dir and masks_dir must exist.")

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    groups: dict[str, list[Path]] = defaultdict(list)
    for img_path in image_paths:
        msk_path = masks_dir / img_path.name
        if not msk_path.is_file():
            raise FileNotFoundError(f"Missing mask for image '{img_path.name}' in {masks_dir}")
        groups[extract_document_group(img_path.name)].append(img_path)

    group_keys = sorted(groups.keys())
    if len(group_keys) < 2:
        raise ValueError("At least 2 distinct document groups are required to create a disjoint split.")

    rng = random.Random(seed)
    rng.shuffle(group_keys)
    val_group_count = max(1, int(round(len(group_keys) * val_ratio)))
    val_groups = set(group_keys[:val_group_count])

    train_img_dir = output_dir / "train" / "images"
    train_msk_dir = output_dir / "train" / "masks"
    valid_img_dir = output_dir / "valid" / "images"
    valid_msk_dir = output_dir / "valid" / "masks"
    for directory in (train_img_dir, train_msk_dir, valid_img_dir, valid_msk_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_records: list[DatasetManifestRecord] = []
    train_count = 0
    valid_count = 0

    for group_id in sorted(groups.keys()):
        split_name = "valid" if group_id in val_groups else "train"
        dst_img_root = valid_img_dir if split_name == "valid" else train_img_dir
        dst_msk_root = valid_msk_dir if split_name == "valid" else train_msk_dir

        for src_img_path in sorted(groups[group_id]):
            src_msk_path = masks_dir / src_img_path.name
            image = cv2.imread(str(src_img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(src_msk_path), cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                raise ValueError(f"Failed to decode pair '{src_img_path.name}'.")

            h, w = image.shape[:2]
            if max(h, w) > max_dim:
                new_h, new_w = resize_with_aspect_ratio((h, w), max_dim=max_dim)
                image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
                mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            else:
                new_h, new_w = h, w

            dst_img_path = dst_img_root / src_img_path.name
            dst_msk_path = dst_msk_root / src_img_path.name
            cv2.imwrite(str(dst_img_path), image)
            cv2.imwrite(str(dst_msk_path), mask)

            fg_ratio = round(float((mask > 0).mean()), 6)
            manifest_records.append(
                DatasetManifestRecord(
                    sample_id=src_img_path.stem,
                    document_group=group_id,
                    split=split_name,
                    image_relpath=str(dst_img_path.relative_to(output_dir).as_posix()),
                    mask_relpath=str(dst_msk_path.relative_to(output_dir).as_posix()),
                    image_sha256=_sha256_file(dst_img_path),
                    mask_sha256=_sha256_file(dst_msk_path),
                    width=new_w,
                    height=new_h,
                    foreground_ratio=fg_ratio,
                )
            )
            if split_name == "valid":
                valid_count += 1
            else:
                train_count += 1

    no_leakage, overlap = validate_split_no_leakage(train_img_dir, valid_img_dir)
    if not no_leakage:
        raise RuntimeError(f"Data leakage detected across train/valid splits: {overlap}")

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        for rec in manifest_records:
            mf.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    return SplitSummary(
        train_count=train_count,
        valid_count=valid_count,
        document_groups=len(group_keys),
        leakage_verified_zero=no_leakage,
        manifest_path=str(manifest_path),
        seed=seed,
    )
