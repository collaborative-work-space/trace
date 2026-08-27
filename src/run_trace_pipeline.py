#!/usr/bin/env python3
"""Run the TRACE dataset-generation pipeline for one tray image folder."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def image_count(dataset: Path) -> int:
    images = dataset / "images"
    if not images.exists():
        return 0
    return sum(1 for p in images.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prompt", default="insect")
    parser.add_argument("--sam3-root", type=Path, default=None)
    parser.add_argument("--sam3-checkpoint", type=Path, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--run-reconstruction", action="store_true")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--min-reconstruction-images", type=int, default=8)
    args = parser.parse_args()

    src = Path(__file__).resolve().parent
    raw = args.output_root / "raw_mot"
    consensus = args.output_root / "consensus_tracks"
    strict_root = args.output_root / "strict40_datasets"
    recon_root = args.output_root / "reconstructions_30k"
    strict_root.mkdir(parents=True, exist_ok=True)

    mot_cmd = [
        sys.executable,
        str(src / "run_sam3_video_mot_folder.py"),
        "--source-dir",
        str(args.source_dir),
        "--workspace",
        str(raw),
        "--prompt",
        args.prompt,
        "--min-frames",
        "6",
        "--min-mean-area-ratio",
        "0.001",
        "--group-only",
        "--gpu",
        str(args.gpu),
    ]
    if args.sam3_root:
        mot_cmd += ["--sam3-root", str(args.sam3_root)]
    if args.sam3_checkpoint:
        mot_cmd += ["--sam3-checkpoint", str(args.sam3_checkpoint)]
    run(mot_cmd)

    run(
        [
            sys.executable,
            str(src / "filter_mot_tracks_consensus.py"),
            "--source-dir",
            str(args.source_dir),
            "--mot-workspace",
            str(raw),
            "--output-root",
            str(consensus),
            "--pair-threshold",
            "0.80",
            "--medoid-threshold",
            "0.82",
            "--silhouette-weight",
            "0.10",
            "--min-track-images",
            "6",
            "--crop-padding",
            "1.18",
            "--output-size",
            "512",
        ]
    )

    for dataset in sorted((consensus / "datasets").glob("track_*_consensus")):
        strict = strict_root / f"{dataset.name}_crop512_strict40"
        run(
            [
                sys.executable,
                str(src / "stage_cropped_masked_insect_dataset.py"),
                "--source-dataset",
                str(dataset),
                "--output-dataset",
                str(strict),
                "--crop-size",
                "512",
                "--target-mask-ratio",
                "0.40",
                "--min-output-mask-ratio",
                "0.40",
                "--drop-below-min-output-mask-ratio",
            ]
        )
        if args.run_reconstruction and image_count(strict) >= int(args.min_reconstruction_images):
            run(
                [
                    sys.executable,
                    str(src / "run_masked_specimen_reconstruction.py"),
                    "--source-dataset",
                    str(strict),
                    "--output-root",
                    str(recon_root),
                    "--experiment-name",
                    f"{dataset.name}_cinematic30k_strict40",
                    "--iterations",
                    str(args.iterations),
                    "--densify-from-iter",
                    "1000",
                    "--densify-until-iter",
                    "12000",
                    "--opacity-reset-interval",
                    "3000",
                ]
            )


if __name__ == "__main__":
    main()

