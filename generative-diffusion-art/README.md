# Generative Diffusion Art

Generates abstract artwork by iteratively denoising Gaussian noise using diffusion process.


## Overview
- Start from pure `Gaussian` noise

- Apply a `fixed` noise schedule

- Iteratively `reverse` the noise process

- Each step `refines` structure from `randomness`

**Core idea**
- Forward diffusion:
    `xₜ = √ᾱₜ · x₀ + √(1 − ᾱₜ) · ε`
- Reverse process:
    `xₜ₋₁ ≈ (xₜ − βₜ · xₜ) / √αₜ + √βₜ · ε`
    Where:
    - `αₜ` controls signal retention
    - `βₜ` controls noise strength
    - `ε ~ N(0, I)`


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```