import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


# Dataset: synthetic shapes
class SyntheticShapes(Dataset):
    def __init__(self, num_images=100, image_size=32):
        self.num_images = num_images
        self.image_size = image_size
        self.data = self.generate_images()
    
    def generate_images(self):
        images = []
        for _ in range(self.num_images):
            img = np.zeros((self.image_size, self.image_size), dtype=np.float32)
            # Random circle
            cx, cy = np.random.randint(5, self.image_size-5, 2)
            r = np.random.randint(3, 8)
            y, x = np.ogrid[:self.image_size, :self.image_size]
            mask = (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2
            img[mask] = 1.0
            images.append(img)
        return np.array(images)[:, None, :, :]  # Add channel dimension
    
    def __len__(self):
        return self.num_images
    
    def __getitem__(self, idx):
        return torch.tensor(self.data[idx])


# Simple Diffusion Model
class SimpleUNet(nn.Module):
    def __init__(self, in_channels=1, hidden_channels=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU()
        )
        self.dec = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, in_channels, 3, padding=1)
        )
    
    def forward(self, x):
        h = self.enc(x)
        return self.dec(h)


# Diffusion Trainer
class DiffusionTrainer:
    def __init__(self, model, dataset, epochs=5, batch_size=16, lr=1e-3, device=None):
        self.model = model
        self.dataset = dataset
        self.dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        self.epochs = epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.optim = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
    
    def train(self):
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch in self.dataloader:
                batch = batch.to(self.device)
                # Forward diffusion: add noise
                noise = torch.randn_like(batch)
                noisy_input = batch + 0.1 * noise
                self.optim.zero_grad()
                output = self.model(noisy_input)
                loss = self.loss_fn(output, batch)
                loss.backward()
                self.optim.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}/{self.epochs} - Loss: {total_loss/len(self.dataloader):.4f}\n")


# CLI Entrypoint
def main():
    dataset = SyntheticShapes(num_images=200, image_size=32)
    model = SimpleUNet()
    trainer = DiffusionTrainer(model, dataset, epochs=10)
    trainer.train()


if __name__ == "__main__":
    main()
