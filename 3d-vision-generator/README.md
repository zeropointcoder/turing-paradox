# 3D Vision Generator

A learnable 3D voxel diffusion model that trains on synthetic voxel data.


## Overview
- Generate synthetic `3D` voxel grids as the dataset.

- Define a `3D` convolutional neural network as the learnable `denoiser`.

- Add progressive noise to voxel grids `(forward diffusion)`.

- Train the network to reconstruct the `original` voxel grid from the `noisy` version `(reverse diffusion)`.

- Evaluate by generating `denoised` voxel samples and inspecting slices.


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 3d_vision_generator.py
```