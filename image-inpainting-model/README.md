# Image Inpainting Model

A neural approach for reconstructing missing regions in small grayscale images without relying on external data sources.


## Overview
- Uses the built-in `scikit-learn digits dataset` (`8×8` grayscale images)

- Random square masks remove image regions

- A `convolutional autoencoder` learns to reconstruct missing pixels

- Optimised using `mean squared error (MSE)`

- Minimise reconstruction loss:
    $$
    \mathcal{L} = \frac{1}{N} \sum (x - \hat{x})^2
    $$

    Where:
    - \( x \) is the original image
    - \( hat{x} \) is the reconstructed output


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### Reconstructed output may appear blurred - Blurriness is the correct optimum for MSE.
```