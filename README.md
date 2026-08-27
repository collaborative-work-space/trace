<h1 align="center">TRACE: Tray-Level Reconstruction and Automated Collection digitisation of Entomological specimens</h1>

<p align="center">
  <a href="https://people.csiro.au/r/a/ahalya-ravendran">Ahalya Ravendran</a>, 
  <a href="https://people.csiro.au/p/m/madhawa-perera">Madhawa Perera</a>, 
  <a href="https://ieeexplore.ieee.org/author/315963702412879">Feng Xu</a>,
  <a href="https://people.csiro.au/z/h/hu1-zhang">Hu Zhang</a>, 
  <a href="https://people.csiro.au/P/L/Lars-Petersson">Lars Petersson</a>, 
  <a href="https://people.csiro.au/W/D/Dadong-Wang">Dadong Wang</a>, 
  <a href="https://people.csiro.au/L/X/Xun-Li">Xun Li</a>
</p>

<p align="center">
  <a href="https://collaborative-work-space.github.io/trace/">Project Page(private)</a>
</p>

## 📌 Overview
**TRACE** is an end-to-end pipeline for converting a tray-level image sequence into per-specimen reconstruction datasets. It uses prompt-driven SAM3 video segmentation and multi-object tracking to segment insects across views, refines track identities using appearance consensus, exports one dataset per specimen, normalizes crops for small-object reconstruction, estimates camera poses with COLMAP and VGGT fallback, and reconstructs each specimen using Gaussian Splatting.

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
- [NerfStudio](https://docs.nerf.studio/quickstart/installation.html) for a Gaussian Splatting backend 

Set the SAM3 checkpoint path before running segmentation:
```bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
export PYTHONPATH=/path/to/sam3:${PYTHONPATH}
```

## Quick Start
### 1. For SAM3-based segmentation
```bash
python src/run_sam3_video_mot_folder.py \
  --source-dir data/camera_11 \
  --workspace outputs/camera_11/raw_mot \
  --prompt insect \
  --min-frames 6 \
  --min-mean-area-ratio 0.001
```

### 2. For refining identities based on appearance consensus individually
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

### 3. For reconstruction with poses generated from COLMAP with VGGT as a fallback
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

## Citation
If this repository helps your research, please cite the TRACE paper:
```bibtex
@inproceedings{trace2026,
  title={TRACE: Towards Scalable Tray-Level Insect Digitisation},
  author={Ahalya Ravendran, Madhawa Perera, Feng Xu, Hu Zhang, Lars Petersson, Dadong Wang, and Xun Li},
  booktitle={DICTA},
  year={2026}
}
```

