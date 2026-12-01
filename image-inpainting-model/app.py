import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits


st.set_page_config(page_title="Image Inpainting", layout="centered")


class MaskGenerator:
    def __init__(self, mask_size=4):
        self.mask_size = mask_size

    def apply(self, images):
        masked = images.copy()
        h, w = images.shape[-2:]
        y = np.random.randint(0, h - self.mask_size)
        x = np.random.randint(0, w - self.mask_size)
        masked[:, y:y + self.mask_size, x:x + self.mask_size] = 0.0
        return masked


class InpaintingAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Trainer:
    def __init__(self, model):
        self.model = model
        self.loss_fn = nn.MSELoss()
        self.optimiser = torch.optim.Adam(model.parameters())

    def train(self, x, y, epochs=15):
        self.model.train()
        for _ in range(epochs):
            pred = self.model(x)
            loss = self.loss_fn(pred, y)
            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()


class InpaintingPipeline:
    def __init__(self):
        digits = load_digits()
        images = digits.images / 16.0
        self.data = torch.tensor(images[:, None, :, :], dtype=torch.float32)
        self.masker = MaskGenerator()
        self.model = InpaintingAutoencoder()
        self.trainer = Trainer(self.model)

    def run(self):
        masked_np = self.masker.apply(self.data.numpy())
        masked = torch.tensor(masked_np, dtype=torch.float32)
        self.trainer.train(masked, self.data)
        reconstructed = self.model(masked)
        return masked, reconstructed


pipeline = InpaintingPipeline()

st.title("Image Inpainting Model")
st.caption("Offline neural reconstruction of masked image regions")

if st.button("Run Inpainting"):
    masked, reconstructed = pipeline.run()
    idx = np.random.randint(0, len(masked))

    col1, col2, col3 = st.columns(3)

    col1.image(
        pipeline.data[idx][0].numpy(),
        caption="Original",
        width=150
    )

    col2.image(
        masked[idx][0].numpy(),
        caption="Masked",
        width=150
    )

    col3.image(
        reconstructed[idx][0].detach().numpy(),
        caption="Reconstructed",
        width=150
    )
