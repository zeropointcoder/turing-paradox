import streamlit as st
import numpy as np
from PIL import Image


class NoiseSchedule:
    def __init__(self, steps: int):
        self.steps = steps
        self.betas = np.linspace(1e-4, 0.02, steps)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = np.cumprod(self.alphas)


class DiffusionModel:
    def __init__(self, image_size: int, schedule: NoiseSchedule):
        self.image_size = image_size
        self.schedule = schedule

    def sample(self) -> np.ndarray:
        x = np.random.randn(self.image_size, self.image_size, 3)

        for t in reversed(range(self.schedule.steps)):
            noise = np.random.randn(*x.shape) if t > 0 else 0
            x = (x - self.schedule.betas[t] * x) / np.sqrt(self.schedule.alphas[t])
            x += np.sqrt(self.schedule.betas[t]) * noise

        return np.clip((x + 1) / 2, 0, 1)


class ArtGenerator:
    def __init__(self, image_size: int, steps: int):
        schedule = NoiseSchedule(steps)
        self.model = DiffusionModel(image_size, schedule)

    def generate(self) -> Image.Image:
        image = self.model.sample()
        return Image.fromarray((image * 255).astype(np.uint8))


def main():
    st.set_page_config(page_title="Latent Brush", layout="centered")
    st.title("Generative Diffusion Art")

    size = st.slider("Image size", 32, 128, 64, step=16)
    steps = st.slider("Diffusion steps", 10, 100, 50, step=10)

    if st.button("Generate artwork"):
        generator = ArtGenerator(size, steps)
        image = generator.generate()
        st.image(image, width=400)


if __name__ == "__main__":
    main()
