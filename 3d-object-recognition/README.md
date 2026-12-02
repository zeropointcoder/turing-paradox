# 3D Object Recognition

Recognition of simple 3D objects using synthetic point cloud geometry.


## Overview
- `3D` objects are generated as `point clouds`:
    - `Cube`: uniform sampling in `ℝ³`
    - `Sphere`: spherical coordinate sampling
    - `Cylinder`: circular base with linear height

- Each point cloud is converted into a compact feature vector:
    - Mean distance to centroid
    - Standard deviation of distances
    - Variance along `x`, `y`, `z` axes

- A Support Vector Machine learns decision boundaries between object types

- Prediction is performed on newly generated point clouds

- Feature concept:
    - Centroid: `c = (1/N) Σ pᵢ`
    - Distance distribution: `dᵢ = ‖pᵢ − c‖`
    - Variance: `Var(x) = E[(x − μ)²]`


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```