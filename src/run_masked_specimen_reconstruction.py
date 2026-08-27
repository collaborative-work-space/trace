#!/usr/bin/env python3
"""Stage one TRACE specimen dataset for pose estimation and Gaussian reconstruction.

This public wrapper records the same reconstruction configuration used by TRACE.
It supports COLMAP-first/VGGT-fallback pose estimation through user-provided
commands so private local training scripts and paths are not embedded in the
repository.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_images(source_dataset: Path, posed_dataset: Path) -> int:
    src = source_dataset / "images"
    dst = posed_dataset / "images"
    reset_dir(dst)
    images = [p for p in sorted(src.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not images:
        raise FileNotFoundError(f"No images found under {src}")
    for path in images:
        shutil.copy2(path, dst / path.name)
    return len(images)


def run_template(template: str, variables: dict[str, str]) -> None:
    cmd = template.format(**variables)
    print("[run]", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--resolution", type=int, default=1)
    parser.add_argument("--data-device", default="cpu")
    parser.add_argument("--min-registered", type=int, default=8)
    parser.add_argument("--densify-from-iter", type=int, default=1000)
    parser.add_argument("--densify-until-iter", type=int, default=12000)
    parser.add_argument("--opacity-reset-interval", type=int, default=3000)
    parser.add_argument("--colmap-command-template", default=os.environ.get("TRACE_COLMAP_POSE_CMD"))
    parser.add_argument("--vggt-command-template", default=os.environ.get("TRACE_VGGT_POSE_CMD"))
    parser.add_argument("--gaussian-command-template", default=os.environ.get("TRACE_GAUSSIAN_TRAIN_CMD"))
    parser.add_argument("--export-command-template", default=os.environ.get("TRACE_GAUSSIAN_EXPORT_CMD"))
    args = parser.parse_args()

    start = time.time()
    posed_dataset = args.output_root / "posed_datasets" / args.experiment_name
    model_dir = args.output_root / "reconstructions" / args.experiment_name
    export_dir = args.output_root / "reconstructions" / f"{args.experiment_name}_export"
    report_dir = args.output_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    image_count = copy_images(args.source_dataset, posed_dataset)
    variables = {
        "source_dataset": str(args.source_dataset),
        "posed_dataset": str(posed_dataset),
        "images_dir": str(posed_dataset / "images"),
        "model_dir": str(model_dir),
        "export_dir": str(export_dir),
        "experiment_name": args.experiment_name,
        "iterations": str(args.iterations),
        "resolution": str(args.resolution),
        "data_device": args.data_device,
        "min_registered": str(args.min_registered),
        "densify_from_iter": str(args.densify_from_iter),
        "densify_until_iter": str(args.densify_until_iter),
        "opacity_reset_interval": str(args.opacity_reset_interval),
    }

    pose_backend = "not_run"
    pose_success = False
    if args.colmap_command_template:
        try:
            run_template(args.colmap_command_template, variables)
            pose_backend = "colmap"
            pose_success = True
        except subprocess.CalledProcessError:
            pose_backend = "colmap_failed"
    if not pose_success and args.vggt_command_template:
        run_template(args.vggt_command_template, variables)
        pose_backend = "vggt"
        pose_success = True

    if args.gaussian_command_template:
        reset_dir(model_dir)
        reset_dir(export_dir)
        run_template(args.gaussian_command_template, variables)
        if args.export_command_template:
            run_template(args.export_command_template, variables)

    report = {
        "source_dataset": str(args.source_dataset),
        "posed_dataset": str(posed_dataset),
        "output_root": str(args.output_root),
        "experiment_name": args.experiment_name,
        "image_count": image_count,
        "pose_report": {"backend": pose_backend, "success": pose_success},
        "iterations": args.iterations,
        "densify_from_iter": args.densify_from_iter,
        "densify_until_iter": args.densify_until_iter,
        "opacity_reset_interval": args.opacity_reset_interval,
        "model_dir": str(model_dir),
        "export_dir": str(export_dir),
        "elapsed_sec": time.time() - start,
    }
    (report_dir / f"{args.experiment_name}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

