# Third-Party Notices

TRACE orchestrates several external research tools. They are not vendored in this repository.

- SAM3 is used for prompt-driven video segmentation and mask propagation.
- COLMAP is used for feature matching and sparse camera pose estimation.
- VGGT is used as a learned pose-estimation fallback when COLMAP cannot register enough masked views.
- Gaussian Splatting / nerfstudio-style splatfacto or cinematic Gaussian training is used for per-specimen reconstruction.

Please install each dependency from its official source and follow its license terms.

