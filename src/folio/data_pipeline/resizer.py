"""Aspect-ratio-preserving image and binary mask resizer."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpeg", ".jpg", ".png", ".bmp", ".webp"})


def resize_with_aspect_ratio(curr_dim: tuple[int, int], max_dim: int = 480) -> tuple[int, int]:
    """Return `(new_height, new_width)` preserving aspect ratio with max side `max_dim`."""
    h, w = curr_dim
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image dimensions: {curr_dim}")
    if h >= w:
        scale = max_dim / float(h)
        return max_dim, max(1, int(round(w * scale)))
    scale = max_dim / float(w)
    return max(1, int(round(h * scale))), max_dim


def _resize_single_file(args: tuple[Path, Path, int, bool]) -> bool:
    src_path, dst_path, max_dim, is_mask = args
    flag = cv2.IMREAD_GRAYSCALE if is_mask else cv2.IMREAD_COLOR
    image = cv2.imread(str(src_path), flag)
    if image is None:
        return False

    h, w = image.shape[:2]
    if max(h, w) > max_dim:
        new_h, new_w = resize_with_aspect_ratio((h, w), max_dim=max_dim)
        interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
        image = cv2.resize(image, (new_w, new_h), interpolation=interp)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(dst_path), image))


def resize_directory(
    source_dir: Path,
    dest_dir: Path,
    max_dim: int = 640,
    is_mask: bool = False,
    workers: int = 1,
) -> int:
    """Resize all supported images in `source_dir` into `dest_dir`."""
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (p, dest_dir / p.name, max_dim, is_mask)
        for p in sorted(source_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not tasks:
        return 0

    if workers <= 1:
        results = [_resize_single_file(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_resize_single_file, tasks))

    return sum(1 for ok in results if ok)
