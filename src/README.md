# TRACE Source Scripts

This folder contains the reproducible scripts used by TRACE in sanitized form.

- `run_sam3_video_mot_folder.py`: stages images/video frames, runs SAM3 video mask propagation from a text prompt, exports per-object masks, overlays, and raw masked datasets.
- `filter_mot_tracks_consensus.py`: applies the paper's appearance-consensus identity refinement to remove observations that do not match the track prototype.
- `stage_cropped_masked_insect_dataset.py`: creates Strict40 occupancy-normalized 512x512 crops for reconstruction.
- `run_masked_specimen_reconstruction.py`: stages a per-specimen dataset for COLMAP/VGGT pose estimation and Gaussian reconstruction through configurable command templates.
- `associate_label_tracks.py`: optional geometry-based association and multi-view fusion of SAM3 label tracks with insect tracks.
- `summarize_dataset_quality.py`: computes paper-facing dataset-generation metrics from saved TRACE outputs.
- `run_trace_pipeline.py`: one-folder orchestration wrapper for the main TRACE workflow.

External model paths and cluster-specific commands should be supplied through arguments or environment variables.

