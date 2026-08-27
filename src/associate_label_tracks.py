#!/usr/bin/env python3
"""Associate SAM3 label tracks with insect tracks and fuse label views.

This consumes:
- existing SAM3-MOT insect tracks
- a separate SAM3 run prompted with "paper label"

It assigns one label track to each insect by geometry, rectifies only the SAM3
label mask pixels, and writes one fused label image per insect. No OCR.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".heic", ".heif"}


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    from PIL import Image
    from pillow_heif import register_heif_opener

    register_heif_opener()
    with Image.open(path) as pil:
        rgb = np.asarray(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def source_index(source_dir: Path) -> dict[str, Path]:
    out = {}
    for path in sorted(source_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS and not path.name.startswith("."):
            out[path.name] = path
            out[path.stem] = path
    return out


def available_object_ids(mask_root: Path) -> list[int]:
    out = []
    for path in sorted(mask_root.glob("object_*")):
        if path.is_dir():
            out.append(int(path.name.split("_")[-1]))
    return out


def load_mask(mask_root: Path, obj_id: int, frame_idx: int, shape: tuple[int, int]) -> np.ndarray:
    path = mask_root / f"object_{obj_id:03d}" / f"{frame_idx:05d}.png"
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros(shape, dtype=bool)
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def order_points(points: np.ndarray) -> np.ndarray:
    pts = points.astype(np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    out = np.zeros((4, 2), dtype=np.float32)
    out[0] = pts[np.argmin(s)]
    out[2] = pts[np.argmax(s)]
    out[1] = pts[np.argmin(diff)]
    out[3] = pts[np.argmax(diff)]
    return out


def geometry_score(insect_box: tuple[int, int, int, int], label_box: tuple[int, int, int, int]) -> float:
    ix1, iy1, ix2, iy2 = insect_box
    lx1, ly1, lx2, ly2 = label_box
    iw = max(1, ix2 - ix1)
    ih = max(1, iy2 - iy1)
    icx = 0.5 * (ix1 + ix2)
    icy = 0.5 * (iy1 + iy2)
    ib = iy2
    lcx = 0.5 * (lx1 + lx2)
    lcy = 0.5 * (ly1 + ly2)
    dx = abs(lcx - icx) / iw
    dy = abs(lcy - icy) / ih
    below = 1.6 if lcy >= icy else 0.35
    near_bottom = 1.45 if lcy >= ib - 0.45 * ih else 0.7
    horizontal_overlap = max(0, min(ix2, lx2) - max(ix1, lx1)) / max(1, min(iw, lx2 - lx1))
    overlap_bonus = 0.55 + horizontal_overlap
    area_term = np.log1p((lx2 - lx1) * (ly2 - ly1))
    return float(below * near_bottom * overlap_bonus * area_term / (0.38 + dx + 0.70 * dy))


def rectified_label(image: np.ndarray, mask: np.ndarray, canvas: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    ys, xs = np.where(mask)
    if len(xs) < 20:
        return None
    pts = np.column_stack([xs, ys]).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    (cx, cy), (rw, rh), angle = rect
    if rw < 20 or rh < 12:
        return None
    # Expand the SAM3 label mask rectangle slightly so printed text at edges is kept.
    rect = ((cx, cy), (rw * 1.18, rh * 1.18), angle)
    quad = order_points(cv2.boxPoints(rect))
    w, h = canvas
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
    warped_mask = cv2.warpPerspective(mask.astype(np.uint8) * 255, matrix, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if warped_mask.mean() < 0.01:
        return None
    # Whiten unsupported pixels so individual crops remain readable.
    clean = warped.copy()
    clean[~warped_mask] = 245
    return clean, warped_mask


def rotate_image_and_mask(image: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    if k == 0:
        return image, mask
    return np.rot90(image, k).copy(), np.rot90(mask, k).copy()


def orient_to_reference(image: np.ndarray, mask: np.ndarray, ref: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if ref is None:
        return image, mask
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    best = (image, mask, -1.0)
    for k in range(4):
        cand, cand_mask = rotate_image_and_mask(image, mask, k)
        if cand.shape != ref.shape:
            cand = cv2.resize(cand, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
            cand_mask = cv2.resize(cand_mask.astype(np.uint8), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        gray = cv2.cvtColor(cand, cv2.COLOR_BGR2GRAY)
        valid = cand_mask
        if valid.mean() < 0.01:
            continue
        # Dark text correlation after masking; simple but robust enough here.
        a = (255 - gray)[valid].astype(np.float32)
        b = (255 - ref_gray)[valid].astype(np.float32)
        if len(a) < 20 or a.std() < 1e-3 or b.std() < 1e-3:
            score = float(a.mean())
        else:
            score = float(np.corrcoef(a, b)[0, 1])
        if score > best[2]:
            best = (cand, cand_mask, score)
    return best[0], best[1]


def label_quality(image: np.ndarray, mask: np.ndarray) -> float:
    if mask.mean() < 0.01:
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    valid = gray[mask]
    if valid.size < 100:
        return 0.0
    sharp = cv2.Laplacian(gray, cv2.CV_32F).var()
    ink = float((valid < 145).mean())
    coverage = float(mask.mean())
    contrast = float(np.percentile(valid, 90) - np.percentile(valid, 10))
    return float(0.035 * sharp + 180.0 * ink + 70.0 * coverage + 0.45 * contrast)


def align_candidate_to_ref(image: np.ndarray, mask: np.ndarray, ref: np.ndarray, ref_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    image, mask = orient_to_reference(image, mask, ref)
    if image.shape != ref.shape:
        image = cv2.resize(image, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST) > 0

    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    common = mask & ref_mask
    corr_before = masked_correlation(img_gray, ref_gray, common)

    warp = np.eye(2, 3, dtype=np.float32)
    try:
        # ECC is only used as a small affine correction after minAreaRect rectification.
        cv2.findTransformECC(
            ref_gray.astype(np.float32) / 255.0,
            img_gray.astype(np.float32) / 255.0,
            warp,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
            inputMask=(mask | ref_mask).astype(np.uint8) * 255,
            gaussFiltSize=5,
        )
        aligned = cv2.warpAffine(image, warp, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
        aligned_mask = cv2.warpAffine(mask.astype(np.uint8) * 255, warp, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        corr_after = masked_correlation(aligned_gray, ref_gray, aligned_mask & ref_mask)
        if corr_after >= corr_before:
            return aligned, aligned_mask, corr_after
    except cv2.error:
        pass
    return image, mask, corr_before


def masked_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if mask.mean() < 0.01:
        return 0.0
    av = (255 - a[mask]).astype(np.float32)
    bv = (255 - b[mask]).astype(np.float32)
    if av.size < 50 or av.std() < 1e-3 or bv.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def fuse_views(views: list[dict], canvas: tuple[int, int]) -> np.ndarray:
    w, h = canvas
    if not views:
        return np.full((h, w, 3), 245, dtype=np.uint8)
    for view in views:
        view["quality"] = label_quality(view["image"], view["mask"])
    views = sorted(views, key=lambda v: (v["quality"], v["score"]), reverse=True)
    ref = views[0]["image"]
    ref_mask = views[0]["mask"]
    fused = ref.copy()
    fused_mask = ref_mask.copy()
    fused_gray = cv2.cvtColor(fused, cv2.COLOR_BGR2GRAY)

    for view in views[1:12]:
        aligned, aligned_mask, corr = align_candidate_to_ref(view["image"], view["mask"], ref, ref_mask)
        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        good_alignment = corr > 0.45
        if not good_alignment:
            continue
        # Conservative compositing: keep the sharp reference and only add pixels
        # where the reference is genuinely blank. This avoids hallucinated
        # mosaics from incompatible partial label views.
        take = aligned_mask & (~fused_mask | ((fused_gray > 220) & (aligned_gray < 190)))
        fused[take] = aligned[take]
        fused_mask |= aligned_mask
        fused_gray = cv2.cvtColor(fused, cv2.COLOR_BGR2GRAY)
    fused[~fused_mask] = 245
    return fused


def resize_pad(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tw, th = size
    h, w = image.shape[:2]
    scale = min(tw / w, th / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    canvas = np.full((th, tw, 3), 245, dtype=np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def put_label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (245, 245, 245), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--insect-consensus-root", type=Path, required=True)
    parser.add_argument("--insect-raw-root", type=Path, required=True)
    parser.add_argument("--label-raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--canvas-width", type=int, default=900)
    parser.add_argument("--canvas-height", type=int, default=520)
    args = parser.parse_args()

    reset_dir(args.output_root)
    views_dir = args.output_root / "rectified_label_views"
    views_dir.mkdir(parents=True, exist_ok=True)

    sources = source_index(args.source_dir)
    manifest = json.loads((args.insect_consensus_root / "consensus_filter_manifest.json").read_text())
    by_track = defaultdict(list)
    for row in manifest:
        if row.get("kept", False):
            by_track[int(row["obj_id"])].append(row)

    label_ids = available_object_ids(args.label_raw_root / "mot_masks")
    scores: dict[tuple[int, int], list[float]] = defaultdict(list)
    obs_records: dict[tuple[int, int], list[dict]] = defaultdict(list)
    canvas = (args.canvas_width, args.canvas_height)

    for insect_id, rows in by_track.items():
        for row in rows:
            frame_idx = int(row["frame_index"])
            source = sources.get(row["source_name"]) or sources.get(Path(row["source_name"]).stem)
            if source is None:
                continue
            image = read_bgr(source)
            shape = image.shape[:2]
            insect_mask = load_mask(args.insect_raw_root / "mot_masks", insect_id, frame_idx, shape)
            ibox = bbox(insect_mask) or tuple(int(v) for v in row["bbox"])
            for label_id in label_ids:
                label_mask = load_mask(args.label_raw_root / "mot_masks", label_id, frame_idx, shape)
                lbox = bbox(label_mask)
                if lbox is None:
                    continue
                overlap = float(np.logical_and(label_mask, insect_mask).sum()) / max(1.0, float(label_mask.sum()))
                if overlap > 0.35:
                    continue
                score = geometry_score(tuple(ibox), lbox)
                if score <= 0:
                    continue
                scores[(insect_id, label_id)].append(score)
                obs_records[(insect_id, label_id)].append({"frame_index": frame_idx, "source_name": row["source_name"], "score": score})

    assigned = {}
    used_labels = set()
    for insect_id in sorted(by_track):
        ranked = []
        for label_id in label_ids:
            vals = scores.get((insect_id, label_id), [])
            if not vals:
                continue
            ranked.append((float(np.mean(sorted(vals, reverse=True)[:5])), label_id))
        ranked.sort(reverse=True)
        for _score, label_id in ranked:
            if label_id not in used_labels:
                assigned[insect_id] = label_id
                used_labels.add(label_id)
                break
        if insect_id not in assigned and ranked:
            assigned[insect_id] = ranked[0][1]

    summary = []
    panels = []
    for insect_id in sorted(by_track):
        track = f"track_{insect_id:03d}"
        label_id = assigned.get(insect_id)
        views = []
        thumbs = []
        if label_id is not None:
            for obs in obs_records.get((insect_id, label_id), []):
                frame_idx = int(obs["frame_index"])
                source = sources.get(obs["source_name"]) or sources.get(Path(obs["source_name"]).stem)
                if source is None:
                    continue
                image = read_bgr(source)
                label_mask = load_mask(args.label_raw_root / "mot_masks", label_id, frame_idx, image.shape[:2])
                rect = rectified_label(image, label_mask, canvas)
                if rect is None:
                    continue
                view, view_mask = rect
                path = views_dir / f"{track}_label_{label_id:03d}_frame_{frame_idx:02d}.png"
                cv2.imwrite(str(path), view)
                views.append({"image": view, "mask": view_mask, "score": float(obs["score"]), "quality": label_quality(view, view_mask), "frame_index": frame_idx, "path": str(path)})
        fused = fuse_views(views, canvas)
        best = sorted(views, key=lambda v: (v["quality"], v["score"]), reverse=True)[0]["image"] if views else np.full((canvas[1], canvas[0], 3), 245, dtype=np.uint8)
        fused_path = args.output_root / f"{track}_label_{label_id if label_id is not None else -1:03d}_fused.png"
        best_path = args.output_root / f"{track}_label_{label_id if label_id is not None else -1:03d}_best.png"
        cv2.imwrite(str(fused_path), fused)
        cv2.imwrite(str(best_path), best)
        summary.append({"track": track, "assigned_label_id": label_id, "views": len(views), "fused": str(fused_path), "best": str(best_path)})

        for v in sorted(views, key=lambda x: (x["quality"], x["score"]), reverse=True)[:8]:
            thumbs.append(put_label(resize_pad(v["image"], (250, 150)), f"f{v['frame_index']:02d} q={v['quality']:.1f}"))
        while len(thumbs) < 8:
            thumbs.append(np.full((150, 250, 3), 245, dtype=np.uint8))
        inputs = np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])])
        outputs = np.hstack([
            put_label(resize_pad(best, (420, 300)), f"{track} best label"),
            put_label(resize_pad(fused, (420, 300)), f"{track} SAM3-label fused"),
        ])
        title = np.full((55, max(inputs.shape[1], outputs.shape[1]), 3), 245, dtype=np.uint8)
        cv2.putText(title, f"{track} -> label_{label_id if label_id is not None else -1:03d}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 3, cv2.LINE_AA)
        width = title.shape[1]
        if inputs.shape[1] < width:
            inputs = np.hstack([inputs, np.full((inputs.shape[0], width - inputs.shape[1], 3), 245, dtype=np.uint8)])
        if outputs.shape[1] < width:
            outputs = np.hstack([outputs, np.full((outputs.shape[0], width - outputs.shape[1], 3), 245, dtype=np.uint8)])
        panels.append(np.vstack([title, inputs, outputs]))

    with (args.output_root / "association_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["track", "assigned_label_id", "views", "fused", "best"])
        writer.writeheader()
        writer.writerows(summary)
    (args.output_root / "association_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if panels:
        width = max(p.shape[1] for p in panels)
        padded = []
        for panel in panels:
            if panel.shape[1] < width:
                panel = np.hstack([panel, np.full((panel.shape[0], width - panel.shape[1], 3), 245, dtype=np.uint8)])
            padded.append(panel)
        cv2.imwrite(str(args.output_root / "sam3_label_association_contact_sheet.png"), np.vstack(padded))
    print(json.dumps({"output_root": str(args.output_root), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
