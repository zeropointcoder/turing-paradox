# Image Diffuser

Train an image diffusion model on generated synthetic shapes.


## Overview
- **Data Generation**: Creates simple `32x32` images with random circles.

- **Forward Diffusion**: Adds `Gaussian` noise to images:  
    $$
    x_{t} = x_0 + \epsilon, \quad \epsilon \sim \mathcal{N}(0, \sigma^2)
    $$

- **Model Architecture**: Small `UNet`-like CNN:
  - Encoder: `Conv → ReLU → Conv → ReLU`
  - Decoder: `Conv → ReLU → Conv`

- **Loss Function**: Mean Squared Error between predicted and original image:
    $$
    \mathcal{L} = \| x_0 - \hat{x}_0 \|^2
    $$

- **Training Loop**:
  1. Sample batch from synthetic dataset
  2. Add noise
  3. Predict clean image
  4. Compute MSE loss
  5. Update weights 


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 image_diffuser.py
```