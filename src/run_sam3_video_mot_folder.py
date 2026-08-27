#!/usr/bin/env python3
"""Run SAM3 video masklet tracking on one folder and export per-object datasets."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAM3_ROOT = os.environ.get("SAM3_ROOT")
DEFAULT_SAM3_CHECKPOINT = os.environ.get("SAM3_CHECKPOINT")

if DEFAULT_SAM3_ROOT and DEFAULT_SAM3_ROOT not in sys.path:
    sys.path.insert(0, DEFAULT_SAM3_ROOT)


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def source_images(source_dir: Path) -> list[Path]:
    images = [
        p
        for p in sorted(source_dir.iterdir())
        if p.is_file()
        and p.suffix.lower()
        in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".heic", ".heif"}
    ]
    if not images:
        raise FileNotFoundError(f"No images found under {source_dir}")
    return images


def read_source_bgr(src: Path, convert_dir: Path) -> np.ndarray:
    image = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if image is not None:
        return image

    converted = convert_dir / f"{src.stem}.jpg"
    convert_dir.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
        from pillow_heif import register_heif_opener

        register_heif_opener()
        with Image.open(src) as pil_image:
            pil_image.convert("RGB").save(converted)
    except Exception:
        subprocess.run(["magick", str(src), str(converted)], check=True)
    image = cv2.imread(str(converted), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read or convert {src}")
    return image


def stage_video_frames(source_dir: Path, frames_dir: Path) -> list[dict]:
    reset_dir(frames_dir)
    convert_dir = frames_dir.parent / "converted_sources"
    if convert_dir.exists():
        shutil.rmtree(convert_dir)
    manifest: list[dict] = []
    for idx, src in enumerate(source_images(source_dir)):
        image = read_source_bgr(src, convert_dir)
        dst = frames_dir / f"{idx:05d}.jpg"
        cv2.imwrite(str(dst), image, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
        manifest.append(
            {
                "frame_index": idx,
                "source_name": src.name,
                "staged_name": dst.name,
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
            }
        )
    return manifest


def color_for_id(obj_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(int(obj_id) * 10007 + 19)
    return tuple(int(x) for x in rng.integers(70, 255, size=3))


def bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def draw_overlay(image: np.ndarray, objects: list[dict]) -> np.ndarray:
    overlay = image.copy()
    for obj in objects:
        color = color_for_id(int(obj["obj_id"]))
        mask = obj["mask"]
        for channel in range(3):
            overlay[:, :, channel][mask] = (
                0.48 * color[channel] + 0.52 * overlay[:, :, channel][mask]
            ).astype(np.uint8)
    for obj in objects:
        bbox = obj["bbox_xyxy"]
        if bbox is None:
            continue
        color = color_for_id(int(obj["obj_id"]))
        x0, y0, x1, y1 = bbox
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, 3)
        label = f"id {int(obj['obj_id'])} p={float(obj['prob']):.2f}"
        cv2.putText(
            overlay,
            label,
            (x0, max(24, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
    return overlay


def ensure_bool_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask.squeeze()
    if mask.shape != shape:
        mask = cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask.astype(bool)


def run_sam3_video(frames_dir: Path, prompt: str, checkpoint: Path, gpu: int) -> dict[int, dict]:
    from sam3.model_builder import build_sam3_video_predictor

    predictor = build_sam3_video_predictor(
        checkpoint_path=str(checkpoint),
        gpus_to_use=[int(gpu)],
    )
    session = predictor.handle_request(
        {"type": "start_session", "resource_path": str(frames_dir)}
    )
    session_id = session["session_id"]
    try:
        first = predictor.handle_request(
            {
                "type": "add_prompt",
                "session_id": session_id,
                "frame_index": 0,
                "text": prompt,
            }
        )
        outputs_by_frame: dict[int, dict] = {int(first["frame_index"]): first["outputs"]}
        for response in predictor.handle_stream_request(
            {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": "both",
                "start_frame_index": 0,
            }
        ):
            outputs_by_frame[int(response["frame_index"])] = response["outputs"]
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})
    return outputs_by_frame


def export_outputs(
    source_dir: Path,
    workspace: Path,
    manifest: list[dict],
    outputs_by_frame: dict[int, dict],
    min_frames: int,
    min_mean_area_ratio: float,
) -> dict:
    masks_root = workspace / "mot_masks"
    datasets_root = workspace / "mot_masked_datasets"
    overlays_root = workspace / "mot_qc_overlays"
    reports_root = workspace / "reports"
    for path in (masks_root, datasets_root, overlays_root, reports_root):
        reset_dir(path)

    observations: list[dict] = []
    by_object: dict[int, list[dict]] = defaultdict(list)
    masks_by_frame_object: dict[tuple[int, int], np.ndarray] = {}
    source_by_name = {p.name: p for p in source_images(source_dir)}

    for row in manifest:
        frame_idx = int(row["frame_index"])
        src_path = source_by_name[row["source_name"]]
        image = read_source_bgr(src_path, workspace / "converted_sources")
        h, w = image.shape[:2]
        outputs = outputs_by_frame.get(frame_idx)
        frame_objects: list[dict] = []
        if outputs is not None:
            obj_ids = list(np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64))
            probs = list(np.asarray(outputs.get("out_probs", []), dtype=np.float32))
            masks = list(outputs.get("out_binary_masks", []))
            for obj_id, prob, raw_mask in zip(obj_ids, probs, masks):
                mask = ensure_bool_mask(raw_mask, (h, w))
                area = int(mask.sum())
                bbox = bbox_from_mask(mask)
                if bbox is None or area == 0:
                    continue
                obs = {
                    "frame_index": frame_idx,
                    "source_name": row["source_name"],
                    "obj_id": int(obj_id),
                    "prob": float(prob),
                    "bbox_xyxy": bbox,
                    "mask_area": area,
                    "mask_area_ratio": float(area) / float(h * w),
                    "centroid_xy": [
                        float(np.where(mask)[1].mean()),
                        float(np.where(mask)[0].mean()),
                    ],
                }
                observations.append(obs)
                by_object[int(obj_id)].append(obs)
                masks_by_frame_object[(frame_idx, int(obj_id))] = mask
                frame_objects.append({**obs, "mask": mask})

        overlay = draw_overlay(image, frame_objects)
        cv2.imwrite(str(overlays_root / f"{frame_idx:05d}_{row['source_name']}.jpg"), overlay)

    kept_ids: list[int] = []
    object_summaries: list[dict] = []
    for obj_id, rows in sorted(by_object.items()):
        mean_area = float(np.mean([r["mask_area_ratio"] for r in rows]))
        keep = len(rows) >= min_frames and mean_area >= min_mean_area_ratio
        object_summaries.append(
            {
                "obj_id": int(obj_id),
                "frames": len(rows),
                "first_frame": int(min(r["frame_index"] for r in rows)),
                "last_frame": int(max(r["frame_index"] for r in rows)),
                "mean_prob": float(np.mean([r["prob"] for r in rows])),
                "mean_mask_area_ratio": mean_area,
                "kept": bool(keep),
            }
        )
        if keep:
            kept_ids.append(int(obj_id))

    kept_set = set(kept_ids)
    for obj_id in kept_ids:
        (masks_root / f"object_{obj_id:03d}").mkdir(parents=True, exist_ok=True)
        (datasets_root / f"insect_{obj_id:03d}" / "images").mkdir(parents=True, exist_ok=True)

    for row in manifest:
        frame_idx = int(row["frame_index"])
        src_path = source_by_name[row["source_name"]]
        image = read_source_bgr(src_path, workspace / "converted_sources")
        h, w = image.shape[:2]
        for obj_id in kept_ids:
            mask = masks_by_frame_object.get((frame_idx, obj_id))
            if mask is None:
                continue
            cv2.imwrite(str(masks_root / f"object_{obj_id:03d}" / f"{frame_idx:05d}.png"), mask.astype(np.uint8) * 255)
            rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = mask.astype(np.uint8) * 255
            rgba[:, :, :3][~mask] = 0
            out_name = f"{frame_idx:05d}_{Path(row['source_name']).stem}.png"
            cv2.imwrite(str(datasets_root / f"insect_{obj_id:03d}" / "images" / out_name), rgba)

    report = {
        "source_dir": str(source_dir),
        "workspace": str(workspace),
        "frame_count": len(manifest),
        "observations": len(observations),
        "kept_object_ids": kept_ids,
        "object_summaries": object_summaries,
        "min_frames": int(min_frames),
        "min_mean_area_ratio": float(min_mean_area_ratio),
        "overlays_dir": str(overlays_root),
        "masked_datasets_dir": str(datasets_root),
    }
    (reports_root / "sam3_video_mot_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports_root / "sam3_video_mot_observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    return report


def run_strict40_and_reconstruction(args: argparse.Namespace, report: dict) -> None:
    strict_root = args.workspace / "mot_strict40_datasets"
    recon_root = args.workspace / "mot_reconstructions"
    strict_root.mkdir(parents=True, exist_ok=True)
    recon_root.mkdir(parents=True, exist_ok=True)
    for obj_id in report["kept_object_ids"]:
        src_dataset = args.workspace / "mot_masked_datasets" / f"insect_{obj_id:03d}"
        strict_dataset = strict_root / f"insect_{obj_id:03d}_crop512_strict40"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src" / "stage_cropped_masked_insect_dataset.py"),
                "--source-dataset",
                str(src_dataset),
                "--output-dataset",
                str(strict_dataset),
                "--crop-size",
                "512",
                "--target-mask-ratio",
                "0.40",
                "--min-output-mask-ratio",
                "0.40",
                "--drop-below-min-output-mask-ratio",
            ],
            check=True,
        )
        if not args.group_only:
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "src" / "run_masked_specimen_reconstruction.py"),
                    "--source-dataset",
                    str(strict_dataset),
                    "--output-root",
                    str(recon_root),
                    "--experiment-name",
                    f"insect_{obj_id:03d}_sam3_video_mot_crop512_strict40_30k",
                    "--iterations",
                    str(args.iterations),
                    "--resolution",
                    str(args.resolution),
                    "--data-device",
                    args.data_device,
                    "--densify-from-iter",
                    str(args.densify_from_iter),
                    "--densify-until-iter",
                    str(args.densify_until_iter),
                    "--opacity-reset-interval",
                    str(args.opacity_reset_interval),
                ],
                check=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--prompt", default="insect")
    parser.add_argument("--sam3-root", type=Path, default=Path(DEFAULT_SAM3_ROOT) if DEFAULT_SAM3_ROOT else None)
    parser.add_argument("--sam3-checkpoint", type=Path, default=Path(DEFAULT_SAM3_CHECKPOINT) if DEFAULT_SAM3_CHECKPOINT else None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--min-frames", type=int, default=8)
    parser.add_argument("--min-mean-area-ratio", type=float, default=0.001)
    parser.add_argument("--group-only", action="store_true")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--resolution", type=int, default=1)
    parser.add_argument("--data-device", default="cpu")
    parser.add_argument("--densify-from-iter", type=int, default=1000)
    parser.add_argument("--densify-until-iter", type=int, default=12000)
    parser.add_argument("--opacity-reset-interval", type=int, default=3000)
    args = parser.parse_args()

    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    if args.sam3_root and str(args.sam3_root) not in sys.path:
        sys.path.insert(0, str(args.sam3_root))
    if args.sam3_checkpoint is None:
        raise ValueError("Set SAM3_CHECKPOINT or pass --sam3-checkpoint /path/to/sam3.pt")
    args.workspace.mkdir(parents=True, exist_ok=True)
    frames_dir = args.workspace / "sam3_video_frames"
    manifest = stage_video_frames(args.source_dir, frames_dir)
    (args.workspace / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    outputs = run_sam3_video(frames_dir, args.prompt, args.sam3_checkpoint, args.gpu)
    report = export_outputs(
        args.source_dir,
        args.workspace,
        manifest,
        outputs,
        int(args.min_frames),
        float(args.min_mean_area_ratio),
    )
    if not args.group_only:
        run_strict40_and_reconstruction(args, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
