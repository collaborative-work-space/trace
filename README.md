<h1 align="center">TRACE: Tray-Level Reconstruction and Automated Collection digitisation of Entomological specimens</h1>

<p align="center">
  Automated multi-specimen insect digitisation from tray-level image or video captures.
</p>

<p align="center">
  <a href="https://collaborative-work-space.github.io/trace/">Project Page</a>
</p>

## Overview

**TRACE** is an end-to-end pipeline for converting a tray-level image sequence into per-specimen reconstruction datasets. It uses prompt-driven SAM3 video segmentation and multi-object tracking to segment insects across views, refines track identities using appearance consensus, exports one dataset per specimen, normalizes crops for small-object reconstruction, estimates camera poses with COLMAP and VGGT fallback, and reconstructs each specimen using Gaussian Splatting.

The repository contains the paper implementation scripts in a sanitized, path-agnostic form. It does not include private datasets, trained checkpoints, cluster logs, or absolute filesystem paths.

## Pipeline

```text
Input tray video or image folder
↓
Frame staging and optional HEIC conversion
↓
SAM3 prompt-based multi-object segmentation and mask propagation
↓
Raw per-object masked dataset export
↓
Appearance-consensus identity refinement
↓
Occupancy-normalized Strict40 crop generation
↓
Camera pose estimation: COLMAP first, VGGT fallback
↓
Gaussian reconstruction: cinematic Gaussian / splatfacto-style training
↓
Web-viewable reconstruction and optional label crop/fusion outputs
```

## Environment Setup

Create a Python environment with the core dependencies:

```bash
conda create -n trace python=3.10 -y
conda activate trace
pip install -r requirements.txt
```

Install these external tools separately:

- [SAM3](https://github.com/facebookresearch/sam3), with a compatible video predictor checkpoint.
- [COLMAP](https://colmap.github.io/) for feature matching and sparse reconstruction.
- A Gaussian Splatting backend such as nerfstudio/splatfacto or the cinematic Gaussian training script used in your environment.
- Optional HEIC support through `pillow-heif` or ImageMagick.

Set the SAM3 checkpoint path before running segmentation:

```bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
export PYTHONPATH=/path/to/sam3:${PYTHONPATH}
```

## Quick Start

### 1. Run SAM3-MOT on a tray folder

```bash
python src/run_sam3_video_mot_folder.py \
  --source-dir data/camera_11 \
  --workspace outputs/camera_11/raw_mot \
  --prompt insect \
  --min-frames 6 \
  --min-mean-area-ratio 0.001
```

This writes:

```text
outputs/camera_11/raw_mot/
├── mot_masks/object_*/
├── mot_masked_datasets/insect_*/images/
├── mot_qc_overlays/
└── reports/
```

### 2. Refine identities by appearance consensus

```bash
python src/filter_mot_tracks_consensus.py \
  --source-dir data/camera_11 \
  --mot-workspace outputs/camera_11/raw_mot \
  --output-root outputs/camera_11/consensus_tracks \
  --pair-threshold 0.80 \
  --medoid-threshold 0.82 \
  --silhouette-weight 0.10 \
  --min-track-images 6 \
  --crop-padding 1.18 \
  --output-size 512
```

### 3. Build Strict40 reconstruction datasets

```bash
python src/stage_cropped_masked_insect_dataset.py \
  --source-dataset outputs/camera_11/consensus_tracks/datasets/track_000_consensus \
  --output-dataset outputs/camera_11/strict40_datasets/track_000_consensus_crop512_strict40 \
  --crop-size 512 \
  --target-mask-ratio 0.40 \
  --min-output-mask-ratio 0.40 \
  --drop-below-min-output-mask-ratio
```

### 4. Estimate poses and reconstruct

TRACE uses COLMAP first and VGGT as a fallback. The public wrapper stages the dataset, runs the pose backend, and calls your configured Gaussian reconstruction command.

```bash
python src/run_masked_specimen_reconstruction.py \
  --source-dataset outputs/camera_11/strict40_datasets/track_000_consensus_crop512_strict40 \
  --output-root outputs/camera_11/reconstructions_30k \
  --experiment-name track_000_consensus_cinematic30k_strict40 \
  --iterations 30000 \
  --densify-from-iter 1000 \
  --densify-until-iter 12000 \
  --opacity-reset-interval 3000
```

## Dataset Quality Evaluation

The paper evaluates TRACE as a dataset-generation pipeline, not only as a reconstruction backend. To reproduce the dataset-quality ablation:

```bash
python src/summarize_dataset_quality.py \
  --outputs-root outputs \
  --summary-json outputs/trace_dataset_quality_summary.json \
  --summary-csv outputs/trace_dataset_quality_summary.csv
```

This reports appearance cohesion, temporal mask consistency, crop stability, viewpoint coverage, image retention, and the percentage of tracks with at least eight valid views.

## Repository Structure

```text
trace/
│── src/                  # TRACE paper pipeline scripts
│── scripts/              # Example shell entry points
│── images/               # Project-page image placeholders
│── css/                  # Project website stylesheet
│── js/                   # Project website script
│── index.html            # Project website main page
│── requirements.txt
│── THIRD_PARTY_NOTICES.md
└── README.md
```

## Notes On Data And Checkpoints

This repository intentionally does not include:

- private insect tray images or videos
- SAM3 checkpoints
- Gaussian reconstruction checkpoints
- Slurm logs or institution-specific paths
- manuscript review-copy metadata

Users should place their own image sequences under `data/` and configure external model/tool paths through command-line arguments or environment variables.

## Citation

If this repository helps your research, please cite the TRACE paper:

```bibtex
@inproceedings{trace2026,
  title={TRACE: Towards Scalable Tray-Level Insect Digitisation},
  author={Anonymous},
  booktitle={DICTA},
  year={2026}
}
```

