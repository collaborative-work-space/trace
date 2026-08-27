#!/usr/bin/env python3
"""Summarize TRACE dataset-generation quality from saved output reports."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


def mean(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def consistency(values: list[float | None]) -> float | None:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    if len(values) == 1:
        return 1.0
    m = statistics.mean(values)
    if m <= 0:
        return None
    return max(0.0, min(1.0, 1.0 - statistics.pstdev(values) / m))


def frame_from_name(name: str) -> int | None:
    match = re.match(r"(\d+)", name)
    return int(match.group(1)) if match else None


def image_count(dataset: Path) -> int:
    images = dataset / "images"
    if not images.exists():
        return 0
    return sum(1 for p in images.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})


def coverage(frames: list[int | None], frame_count: int | None) -> float | None:
    frames = [f for f in frames if f is not None]
    if not frames:
        return None
    denom = frame_count - 1 if frame_count and frame_count > 1 else max(max(frames) - min(frames), 1)
    return (max(frames) - min(frames)) / denom if denom else 1.0


def summarize_method(name: str, rows: list[dict], retained: int, total: int) -> dict:
    tracks = len(rows)
    ready = sum(1 for row in rows if row["views"] >= 8)
    return {
        "method": name,
        "tracks": tracks,
        "avg_images_per_specimen": mean([row["views"] for row in rows]),
        "image_retention_percent": 100.0 * retained / total if total else None,
        "reconstruction_ready": ready,
        "reconstruction_ready_percent": 100.0 * ready / tracks if tracks else None,
        "appearance_cohesion": mean([row.get("appearance") for row in rows]),
        "temporal_mask_consistency": mean([row.get("mask_consistency") for row in rows]),
        "viewpoint_coverage_percent": 100.0 * mean([row.get("coverage") for row in rows]) if mean([row.get("coverage") for row in rows]) is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--summary-csv", type=Path, default=None)
    args = parser.parse_args()

    methods = {"raw_sam3_mot": [], "identity_consensus": [], "trace": []}
    retained = {key: 0 for key in methods}
    total = {key: 0 for key in methods}

    for tray in sorted(args.outputs_root.glob("camera_*")):
        raw_report = tray / "raw_mot" / "reports" / "sam3_video_mot_report.json"
        obs_report = tray / "raw_mot" / "reports" / "sam3_video_mot_observations.json"
        if not raw_report.exists() or not obs_report.exists():
            continue
        raw = json.loads(raw_report.read_text())
        observations = json.loads(obs_report.read_text())
        frame_count = raw.get("frame_count")
        by_obj: dict[int, list[dict]] = {}
        for obs in observations:
            by_obj.setdefault(int(obs["obj_id"]), []).append(obs)

        reports_by_obj = {}
        reports_by_track = {}
        for report_path in sorted((tray / "consensus_tracks").glob("track_*_consensus_report.json")):
            report = json.loads(report_path.read_text())
            track_id = int(re.search(r"track_(\d+)", report_path.name).group(1))
            obj_id = int(report.get("obj_id", track_id))
            reports_by_obj[obj_id] = report
            reports_by_track[track_id] = report

        for dataset in sorted((tray / "raw_mot" / "mot_masked_datasets").glob("insect_*")):
            obj_id = int(dataset.name.split("_")[-1])
            obs = by_obj.get(obj_id, [])
            report = reports_by_obj.get(obj_id, {})
            records = report.get("records", [])
            views = image_count(dataset) or len(obs)
            methods["raw_sam3_mot"].append(
                {
                    "views": views,
                    "appearance": mean([row.get("similarity_to_medoid") for row in records]),
                    "mask_consistency": consistency([row.get("mask_area_ratio") for row in obs]),
                    "coverage": coverage([row.get("frame_index") for row in obs], frame_count),
                }
            )
            retained["raw_sam3_mot"] += views
            total["raw_sam3_mot"] += views

        obs_by_frame = {(int(obs["obj_id"]), int(obs["frame_index"])): obs for obs in observations}
        for dataset in sorted((tray / "consensus_tracks" / "datasets").glob("track_*_consensus")):
            track_id = int(re.search(r"track_(\d+)", dataset.name).group(1))
            report = reports_by_track.get(track_id, {})
            obj_id = int(report.get("obj_id", track_id))
            records = [row for row in report.get("records", []) if row.get("kept", True)]
            areas = [obs_by_frame.get((obj_id, int(row.get("frame_index", -1))), {}).get("mask_area_ratio") for row in records]
            views = image_count(dataset) or len(records)
            methods["identity_consensus"].append(
                {
                    "views": views,
                    "appearance": mean([row.get("similarity_to_medoid") for row in records]),
                    "mask_consistency": consistency(areas),
                    "coverage": coverage([row.get("frame_index") for row in records], frame_count),
                }
            )
            retained["identity_consensus"] += views
            total["identity_consensus"] += int(report.get("input_candidates", len(records)) or views)

        for crop_report in sorted((tray / "strict40_datasets").glob("track_*_crop512_strict40/crop_report.json")):
            report = json.loads(crop_report.read_text())
            manifest_path = crop_report.parent / "crop_manifest.json"
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
            kept = [row for row in manifest if not row.get("dropped", False)]
            frames = [frame_from_name(row.get("image", "")) for row in kept]
            track_id = int(re.search(r"track_(\d+)", crop_report.parent.name).group(1))
            consensus_report = reports_by_track.get(track_id, {})
            sim_by_frame = {
                row.get("frame_index"): row.get("similarity_to_medoid")
                for row in consensus_report.get("records", [])
                if row.get("kept", True)
            }
            views = int(report.get("kept_image_count", len(kept)))
            methods["trace"].append(
                {
                    "views": views,
                    "appearance": mean([sim_by_frame.get(frame) for frame in frames]),
                    "mask_consistency": consistency([row.get("output_mask_ratio") for row in kept]),
                    "coverage": coverage(frames, frame_count),
                }
            )
            retained["trace"] += views
            total["trace"] += int(consensus_report.get("input_candidates", report.get("image_count", views)) or views)

    summary = [
        summarize_method("Raw SAM3-MOT", methods["raw_sam3_mot"], retained["raw_sam3_mot"], total["raw_sam3_mot"]),
        summarize_method("SAM3-MOT + Identity Consensus", methods["identity_consensus"], retained["identity_consensus"], total["identity_consensus"]),
        summarize_method("TRACE Dataset Generation", methods["trace"], retained["trace"], total["trace"]),
    ]

    print(json.dumps(summary, indent=2))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    if args.summary_csv:
        args.summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)


if __name__ == "__main__":
    main()

