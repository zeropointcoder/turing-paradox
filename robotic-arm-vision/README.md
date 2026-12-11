# Robotic Arm using Vision

Control a robotic arm using vision-based input.


## Overview
- Synthetic dataset of coloured `dots` is generated to represent arm targets.

- A simple linear model maps downsampled spatial features of the image to normalised `arm` coordinates:
    - Input: flattened downsampled image vector `F = flatten(downsample(img, 8×8×3))`
    - Output: predicted coordinates `P = F @ W` where `W` is the weight matrix

- Training: gradient descent updates weights to minimise squared error:
    - Loss: `L = ||Y_true - Y_pred||^2`
    - Update: `W = W - lr * dL/dW`

- Evaluation: Euclidean distance between `predicted` and `true` coordinates, also displayed in pixels.

- Predicted coordinates are passed to a `2`-link inverse kinematics solver to visualise arm motion.
    - `Perception` → `Learning` → `Evaluation` → `Control` → `Visualisation`


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```