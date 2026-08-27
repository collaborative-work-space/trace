#!/usr/bin/env python3
"""Crop masked insect images to centered 512x512 reconstruction inputs."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def image_paths(images_dir: Path) -> list[Path]:
    images = [
        p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    ]
    if not images:
        raise FileNotFoundError(images_dir)
    return images


def read_rgba(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        alpha = (np.any(image > 0, axis=2).astype(np.uint8) * 255)[:, :, None]
        image = np.concatenate([image, alpha], axis=2)
    return image


def crop_with_padding(image: np.ndarray, cx: float, cy: float, side: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1 = x0 + side
    y1 = y0 + side

    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(w, x1)
    src_y1 = min(h, y1)

    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    crop = np.zeros((side, side, 4), dtype=image.dtype)
    crop[dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = image[src_y0:src_y1, src_x0:src_x1]
    return crop, (x0, y0, x1, y1)


def resized_mask_ratio(crop: np.ndarray, crop_size: int) -> float:
    out = cv2.resize(crop, (int(crop_size), int(crop_size)), interpolation=cv2.INTER_AREA)
    return float(np.count_nonzero(out[:, :, 3] > 0)) / float(int(crop_size) * int(crop_size))


def shrink_to_mask_ratio(
    image: np.ndarray,
    cx: float,
    cy: float,
    side: int,
    crop_size: int,
    min_mask_ratio: float,
) -> tuple[np.ndarray, tuple[int, int, int, int], int, bool, float]:
    if min_mask_ratio <= 0.0:
        crop, crop_box = crop_with_padding(image, cx, cy, side)
        return crop, crop_box, side, False, resized_mask_ratio(crop, crop_size)

    best_crop, best_box = crop_with_padding(image, cx, cy, side)
    best_side = side
    best_ratio = resized_mask_ratio(best_crop, crop_size)
    if best_ratio >= min_mask_ratio:
        return best_crop, best_box, best_side, False, best_ratio

    candidate = max(16, int(round(side * 0.94)))
    clipped = False
    while candidate >= 16:
        crop, crop_box = crop_with_padding(image, cx, cy, candidate)
        ratio = resized_mask_ratio(crop, crop_size)
        if ratio >= best_ratio:
            best_crop, best_box, best_side, best_ratio = crop, crop_box, candidate, ratio
        if ratio >= min_mask_ratio:
            clipped = candidate < side
            return crop, crop_box, candidate, clipped, ratio
        candidate = int(round(candidate * 0.94))
        if candidate == best_side:
            candidate -= 1

    return best_crop, best_box, best_side, best_side < side, best_ratio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--output-dataset", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--target-mask-ratio", type=float, default=0.40)
    parser.add_argument("--min-output-mask-ratio", type=float, default=0.0)
    parser.add_argument("--drop-below-min-output-mask-ratio", action="store_true")
    parser.add_argument("--bbox-padding", type=float, default=1.08)
    args = parser.parse_args()

    src_images = args.source_dataset / "images"
    dst_images = args.output_dataset / "images"
    reset_dir(dst_images)
    args.output_dataset.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for path in image_paths(src_images):
        rgba = read_rgba(path)
        mask = rgba[:, :, 3] > 0
        if not np.any(mask):
            h, w = rgba.shape[:2]
            cx, cy = w / 2.0, h / 2.0
            side = min(h, w)
            bbox = [0, 0, w, h]
            mask_area = 0
        else:
            ys, xs = np.where(mask)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            bbox = [x0, y0, x1, y1]
            cx = float(xs.mean())
            cy = float(ys.mean())
            mask_area = int(mask.sum())
            side_for_ratio = math.sqrt(mask_area / max(float(args.target_mask_ratio), 1e-6))
            side_for_bbox = max(x1 - x0, y1 - y0) * float(args.bbox_padding)
            side = max(8, int(math.ceil(max(side_for_ratio, side_for_bbox))))

        crop, crop_box, side, clipped_for_ratio, out_mask_ratio = shrink_to_mask_ratio(
            rgba,
            cx,
            cy,
            side,
            int(args.crop_size),
            float(args.min_output_mask_ratio),
        )
        out = cv2.resize(crop, (int(args.crop_size), int(args.crop_size)), interpolation=cv2.INTER_AREA)
        dropped = bool(
            args.drop_below_min_output_mask_ratio
            and float(args.min_output_mask_ratio) > 0.0
            and out_mask_ratio < float(args.min_output_mask_ratio)
        )
        if not dropped:
            cv2.imwrite(str(dst_images / path.name), out)
        rows.append(
            {
                "image": path.name,
                "dropped": dropped,
                "source_size": [int(rgba.shape[1]), int(rgba.shape[0])],
                "mask_bbox": bbox,
                "mask_area": int(mask_area),
                "crop_box": list(map(int, crop_box)),
                "crop_side": int(side),
                "clipped_for_mask_ratio": bool(clipped_for_ratio),
                "output_size": [int(args.crop_size), int(args.crop_size)],
                "output_mask_ratio": out_mask_ratio,
            }
        )
        status = "drop" if dropped else "keep"
        print(f"[crop] {path.name}: mask_ratio={out_mask_ratio:.3f} {status}", flush=True)

    kept_rows = [r for r in rows if not r.get("dropped")]
    report = {
        "source_dataset": str(args.source_dataset),
        "output_dataset": str(args.output_dataset),
        "crop_size": int(args.crop_size),
        "target_mask_ratio": float(args.target_mask_ratio),
        "min_output_mask_ratio": float(args.min_output_mask_ratio),
        "image_count": len(rows),
        "kept_image_count": len(kept_rows),
        "dropped_image_count": len(rows) - len(kept_rows),
        "drop_below_min_output_mask_ratio": bool(args.drop_below_min_output_mask_ratio),
        "min_output_mask_ratio": min((r["output_mask_ratio"] for r in kept_rows), default=0.0),
        "median_output_mask_ratio": float(np.median([r["output_mask_ratio"] for r in kept_rows])) if kept_rows else 0.0,
    }
    (args.output_dataset / "crop_manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output_dataset / "crop_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
