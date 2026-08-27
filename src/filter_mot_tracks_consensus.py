#!/usr/bin/env python3
"""Purify SAM3-MOT tracks by consensus appearance before reconstruction.

This pass is intentionally conservative: it prefers dropping a valid view over
keeping a crop from the wrong insect.  It should be run after SAM3 video MOT and
before pose/reconstruction staging.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".heic", ".heif"}


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def image_paths(source_dir: Path) -> list[Path]:
    paths = [p for p in sorted(source_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not paths:
        raise FileNotFoundError(f"No images found under {source_dir}")
    return paths


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    from PIL import Image
    from pillow_heif import register_heif_opener

    register_heif_opener()
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_square(
    image: np.ndarray, mask: np.ndarray, cx: float, cy: float, side: int
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    h, w = image.shape[:2]
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x1 = x0 + side
    y1 = y0 + side
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    dx0, dy0 = sx0 - x0, sy0 - y0
    out_img = np.zeros((side, side, 3), dtype=image.dtype)
    out_mask = np.zeros((side, side), dtype=np.uint8)
    out_img[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = image[sy0:sy1, sx0:sx1]
    out_mask[dy0 : dy0 + (sy1 - sy0), dx0 : dx0 + (sx1 - sx0)] = mask[sy0:sy1, sx0:sx1].astype(np.uint8)
    return out_img, out_mask, (x0, y0, x1, y1)


def save_rgba(image: np.ndarray, mask: np.ndarray, path: Path, output_size: int) -> None:
    if output_size and image.shape[0] != output_size:
        image = cv2.resize(image, (output_size, output_size), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), (output_size, output_size), interpolation=cv2.INTER_NEAREST) > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    m = mask > 0
    rgba[:, :, 3] = m.astype(np.uint8) * 255
    rgba[:, :, :3][~m] = 0
    cv2.imwrite(str(path), rgba)


def l1_normalize(vec: np.ndarray) -> np.ndarray:
    vec = vec.astype(np.float32)
    return vec / max(float(vec.sum()), 1e-8)


def masked_hist_features(bgr: np.ndarray, mask: np.ndarray, silhouette_weight: float) -> np.ndarray:
    m = mask > 0
    if not np.any(m):
        return np.zeros(128, dtype=np.float32)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h_hist = cv2.calcHist([hsv], [0], m.astype(np.uint8), [32], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], m.astype(np.uint8), [16], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], m.astype(np.uint8), [16], [0, 256]).ravel()
    hist = np.concatenate([l1_normalize(h_hist), l1_normalize(s_hist), l1_normalize(v_hist)])

    pix_lab = lab[m].astype(np.float32)
    lab_stats = np.concatenate([pix_lab.mean(axis=0) / 255.0, pix_lab.std(axis=0) / 255.0])

    ys, xs = np.where(m)
    h, w = m.shape
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    box_w = max(int(x1 - x0), 1)
    box_h = max(int(y1 - y0), 1)
    extent = float(m.sum()) / float(box_w * box_h)
    aspect = float(box_w) / float(box_h)
    area_ratio = float(m.mean())

    silhouette = cv2.resize(m.astype(np.float32), (16, 16), interpolation=cv2.INTER_AREA).ravel()
    shape = np.array([extent, math.log(max(aspect, 1e-6)), area_ratio], dtype=np.float32)
    # Colour/texture is more stable than silhouette under turntable viewpoint
    # changes, so silhouette is a weak cue rather than the identity driver.
    feat = np.concatenate(
        [
            2.0 * hist,
            1.5 * lab_stats.astype(np.float32),
            0.35 * shape,
            float(silhouette_weight) * silhouette.astype(np.float32),
        ]
    )
    norm = float(np.linalg.norm(feat))
    return feat / max(norm, 1e-8)


def cosine_matrix(features: np.ndarray) -> np.ndarray:
    return np.clip(features @ features.T, -1.0, 1.0)


def connected_components(adj: np.ndarray) -> list[list[int]]:
    n = adj.shape[0]
    seen = np.zeros(n, dtype=bool)
    comps: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        q: deque[int] = deque([start])
        comp: list[int] = []
        while q:
            i = q.popleft()
            comp.append(i)
            for j in np.where(adj[i])[0]:
                if not seen[j]:
                    seen[j] = True
                    q.append(int(j))
        comps.append(comp)
    return comps


def pick_consensus(features: np.ndarray, pair_threshold: float, medoid_threshold: float) -> tuple[set[int], dict]:
    n = int(features.shape[0])
    if n == 1:
        return {0}, {"medoid_index": 0, "components": [[0]], "similarities_to_medoid": [1.0]}

    sim = cosine_matrix(features)
    adj = sim >= float(pair_threshold)
    np.fill_diagonal(adj, True)
    comps = connected_components(adj)
    comps.sort(key=lambda c: (len(c), float(np.mean(sim[np.ix_(c, c)]))), reverse=True)
    main = comps[0]
    sub = sim[np.ix_(main, main)]
    medoid_local = int(np.argmax(np.median(sub, axis=1)))
    medoid = int(main[medoid_local])
    sims_to_medoid = sim[:, medoid]
    keep = {int(i) for i in main if sims_to_medoid[i] >= float(medoid_threshold)}
    return keep, {
        "medoid_index": medoid,
        "components": [[int(i) for i in c] for c in comps],
        "similarities_to_medoid": [float(x) for x in sims_to_medoid],
        "mean_pair_similarity": float(np.mean(sim[np.triu_indices(n, 1)])) if n > 1 else 1.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--mot-workspace", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pair-threshold", type=float, default=0.80)
    parser.add_argument("--medoid-threshold", type=float, default=0.82)
    parser.add_argument("--min-track-images", type=int, default=6)
    parser.add_argument("--crop-padding", type=float, default=1.18)
    parser.add_argument("--output-size", type=int, default=512)
    parser.add_argument("--silhouette-weight", type=float, default=0.10)
    parser.add_argument("--track-ids", nargs="*", type=int, default=None)
    args = parser.parse_args()

    report = json.loads((args.mot_workspace / "reports" / "sam3_video_mot_report.json").read_text())
    obj_ids = [int(x) for x in report.get("kept_object_ids", [])]
    if args.track_ids:
        wanted = {int(x) for x in args.track_ids}
        obj_ids = [x for x in obj_ids if x in wanted]
    sources = image_paths(args.source_dir)
    reset_dir(args.output_root)
    datasets = args.output_root / "datasets"
    overlays = args.output_root / "qc_overlays"

    manifest_rows: list[dict] = []
    for obj_id in obj_ids:
        candidates = []
        max_side = 0
        for frame_idx, src in enumerate(sources):
            mask_path = args.mot_workspace / "mot_masks" / f"object_{obj_id:03d}" / f"{frame_idx:05d}.png"
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None or not np.any(mask):
                continue
            img = read_bgr(src)
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            bbox = mask_bbox(mask)
            if bbox is None:
                continue
            x0, y0, x1, y1 = bbox
            side = max(32, int(math.ceil(max(x1 - x0, y1 - y0) * float(args.crop_padding))))
            max_side = max(max_side, side)
            candidates.append((frame_idx, src, img, mask > 0, (x0 + x1) / 2.0, (y0 + y1) / 2.0, bbox))

        if not candidates:
            continue

        max_side = int(math.ceil(max_side / 8) * 8)
        crops = []
        features = []
        for item in candidates:
            frame_idx, src, img, mask, cx, cy, bbox = item
            crop_img, crop_mask, crop_box = crop_square(img, mask, cx, cy, max_side)
            crops.append((item, crop_img, crop_mask, crop_box))
            features.append(masked_hist_features(crop_img, crop_mask, float(args.silhouette_weight)))

        keep_indices, consensus = pick_consensus(
            np.stack(features, axis=0), float(args.pair_threshold), float(args.medoid_threshold)
        )
        if len(keep_indices) < int(args.min_track_images):
            keep_indices = set()

        track_dir = datasets / f"track_{obj_id:03d}_consensus"
        kept = 0
        dropped = 0
        records = []
        for i, (item, crop_img, crop_mask, crop_box) in enumerate(crops):
            frame_idx, src, _img, _mask, _cx, _cy, bbox = item
            sim = float(consensus["similarities_to_medoid"][i])
            is_keep = i in keep_indices
            rec = {
                "obj_id": int(obj_id),
                "frame_index": int(frame_idx),
                "source_name": src.name,
                "similarity_to_medoid": sim,
                "bbox": list(map(int, bbox)),
                "crop_box": list(map(int, crop_box)),
                "kept": bool(is_keep),
            }
            records.append(rec)
            manifest_rows.append(rec)
            if is_keep:
                kept += 1
                save_rgba(crop_img, crop_mask, track_dir / "images" / f"{frame_idx:05d}_{src.stem}.png", int(args.output_size))
                ov = crop_img.copy()
                ov[:, :, 1][crop_mask > 0] = 255
                save_rgba(ov, np.ones(crop_mask.shape, dtype=bool), overlays / f"track_{obj_id:03d}" / f"{frame_idx:05d}_{src.stem}.png", int(args.output_size))
            else:
                dropped += 1

        track_report = {
            "obj_id": int(obj_id),
            "input_candidates": len(candidates),
            "kept": kept,
            "dropped": dropped,
            "crop_side": max_side,
            "pair_threshold": float(args.pair_threshold),
            "medoid_threshold": float(args.medoid_threshold),
            "consensus": consensus,
            "records": records,
        }
        (args.output_root / f"track_{obj_id:03d}_consensus_report.json").write_text(json.dumps(track_report, indent=2) + "\n")
        print(f"[consensus] track {obj_id:03d}: kept={kept} dropped={dropped} crop_side={max_side}", flush=True)

    summary = {
        "source_dir": str(args.source_dir),
        "mot_workspace": str(args.mot_workspace),
        "output_root": str(args.output_root),
        "pair_threshold": float(args.pair_threshold),
        "medoid_threshold": float(args.medoid_threshold),
        "silhouette_weight": float(args.silhouette_weight),
        "tracks": obj_ids,
    }
    (args.output_root / "consensus_filter_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_root / "consensus_filter_manifest.json").write_text(json.dumps(manifest_rows, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
