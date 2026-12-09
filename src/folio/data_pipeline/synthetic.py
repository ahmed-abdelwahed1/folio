"""Deterministic synthetic document-on-background dataset compositor.

Generates perspective-warped document composites paired with exact binary segmentation
masks (`{0, 255}`) and optional photometric/geometric augmentations for DeepLabV3 training.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image


@dataclass(frozen=True)
class SyntheticConfig:
    """Configuration for synthetic document-on-background dataset generation."""

    backgrounds_per_doc: int = 6
    distortion_scale: float = 0.55
    scale_range: tuple[float, float] = (1.1, 1.4)
    seed: int = 42


def compute_random_canvas_size(
    doc_height: int,
    doc_width: int,
    scale_range: tuple[float, float],
    rng: random.Random,
) -> tuple[int, int]:
    """Scale document dimensions randomly within `scale_range`."""
    factor = rng.uniform(scale_range[0], scale_range[1])
    return max(doc_height, int(factor * doc_height)), max(doc_width, int(factor * doc_width))


def select_random_crop(
    bg_height: int,
    bg_width: int,
    crop_height: int,
    crop_width: int,
    rng: random.Random,
) -> tuple[int, int, int, int]:
    """Select random valid `(ymin, xmin, ymax, xmax)` region inside a background."""
    max_x = max(0, bg_width - crop_width)
    max_y = max(0, bg_height - crop_height)
    xmin = rng.randint(0, max_x)
    ymin = rng.randint(0, max_y)
    return ymin, xmin, ymin + crop_height, xmin + crop_width


def composite_document_on_background(
    background_patch_rgb: np.ndarray,
    document_rgb: np.ndarray,
    document_mask_rgb: np.ndarray,
) -> np.ndarray:
    """Alpha-composite a warped document onto a background patch using its binary mask."""
    fg_mask = document_mask_rgb == 255
    output = background_patch_rgb.copy()
    output[fg_mask] = document_rgb[fg_mask]
    return output.astype(np.uint8)


def _extract_warped_region(image: Image.Image, startpoints: list, endpoints: list) -> np.ndarray:
    transformed = TF.perspective(
        image,
        startpoints,
        endpoints,
        fill=0,
        interpolation=T.InterpolationMode.NEAREST,
    )
    xs = [p[0] for p in endpoints]
    ys = [p[1] for p in endpoints]
    ymin, xmin = min(ys), min(xs)
    height, width = max(1, max(ys) - ymin), max(1, max(xs) - xmin)
    return np.asarray(transformed)[ymin : ymin + height, xmin : xmin + width, :]


def generate_perspective_pairs(
    image: Image.Image,
    mask: Image.Image,
    count: int,
    distortion_scale: float = 0.55,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Apply identical deterministic random perspective warps to both image and mask."""
    width, height = image.size
    transformer = T.RandomPerspective(
        distortion_scale=distortion_scale,
        p=1.0,
        interpolation=T.InterpolationMode.NEAREST,
    )

    torch.manual_seed(seed)
    warped_imgs = [
        _extract_warped_region(image, *transformer.get_params(width, height, distortion_scale))
        for _ in range(count)
    ]

    torch.manual_seed(seed)
    warped_msks = [
        _extract_warped_region(mask, *transformer.get_params(width, height, distortion_scale))
        for _ in range(count)
    ]
    return warped_imgs, warped_msks


def generate_synthetic_dataset(
    doc_images_dir: Path,
    doc_masks_dir: Path,
    backgrounds_dir: Path,
    output_dir: Path,
    config: SyntheticConfig | None = None,
) -> int:
    """Generate synthetic perspective-warped document composites and exact binary masks."""
    cfg = config or SyntheticConfig()
    rng = random.Random(cfg.seed)

    doc_imgs = sorted(p for p in doc_images_dir.iterdir() if p.is_file())
    bck_imgs = sorted(p for p in backgrounds_dir.iterdir() if p.is_file())
    if not doc_imgs:
        raise ValueError(f"No document images found in {doc_images_dir}")
    if len(bck_imgs) < cfg.backgrounds_per_doc:
        raise ValueError(
            f"Need at least {cfg.backgrounds_per_doc} backgrounds, found {len(bck_imgs)}."
        )

    out_img_dir = output_dir / "images"
    out_msk_dir = output_dir / "masks"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_msk_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    for doc_idx, img_path in enumerate(doc_imgs):
        msk_path = doc_masks_dir / img_path.name
        if not msk_path.is_file():
            continue

        orig_img = Image.open(img_path).convert("RGB")
        orig_msk = Image.open(msk_path).convert("RGB")

        warped_imgs, warped_msks = generate_perspective_pairs(
            orig_img,
            orig_msk,
            count=cfg.backgrounds_per_doc,
            distortion_scale=cfg.distortion_scale,
            seed=cfg.seed + doc_idx,
        )
        chosen_bcks = rng.sample(bck_imgs, k=cfg.backgrounds_per_doc)

        for bck_idx, bck_path in enumerate(chosen_bcks):
            bck_bgr = cv2.imread(str(bck_path), cv2.IMREAD_COLOR)
            if bck_bgr is None:
                continue
            bck_rgb = cv2.cvtColor(bck_bgr, cv2.COLOR_BGR2RGB)
            doc_img = warped_imgs[bck_idx]
            doc_msk = np.where(warped_msks[bck_idx] > 127, 255, 0).astype(np.uint8)

            doc_h, doc_w = doc_img.shape[:2]
            canvas_h, canvas_w = compute_random_canvas_size(doc_h, doc_w, cfg.scale_range, rng)
            bck_resized = cv2.resize(bck_rgb, (canvas_w, canvas_h), interpolation=cv2.INTER_CUBIC)

            ymin, xmin, ymax, xmax = select_random_crop(canvas_h, canvas_w, doc_h, doc_w, rng)
            patch = bck_resized[ymin:ymax, xmin:xmax, :]
            bck_resized[ymin:ymax, xmin:xmax, :] = composite_document_on_background(patch, doc_img, doc_msk)

            full_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
            full_mask[ymin:ymax, xmin:xmax] = doc_msk[:, :, 0]

            save_name = f"{doc_idx:04d}_bck_{bck_idx:02d}.png"
            cv2.imwrite(str(out_img_dir / save_name), cv2.cvtColor(bck_resized, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(out_msk_dir / save_name), full_mask)
            written += 1

    return written
