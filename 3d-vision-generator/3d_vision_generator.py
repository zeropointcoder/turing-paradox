import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# Synthetic 3D voxel dataset
class VoxelDataset:
    def __init__(self, size=16, num_samples=100):
        self.size = size
        self.num_samples = num_samples
        self.data = self.generate_voxels()
    
    def generate_voxels(self):
        return np.random.randint(0, 2, (self.num_samples, 1, self.size, self.size, self.size)).astype(np.float32)

    def get_tensor_data(self):
        return torch.tensor(self.data)


# Simple 3D CNN as denoiser
class VoxelDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv3d(1, 8, 3, padding=1), nn.ReLU(),
            nn.Conv3d(8, 16, 3, padding=1), nn.ReLU(),
            nn.Conv3d(16, 8, 3, padding=1), nn.ReLU(),
            nn.Conv3d(8, 1, 3, padding=1), nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)


# Diffusion process
class Diffusion:
    def __init__(self, steps=10, beta=0.1):
        self.steps = steps
        self.beta = beta
    
    def forward_diffusion(self, x):
        noisy = x.clone()
        for _ in range(self.steps):
            noise = torch.randn_like(x)
            noisy = (1 - self.beta)**0.5 * noisy + self.beta**0.5 * noise
        return noisy


# Training loop
class Trainer:
    def __init__(self, model, dataset, diffusion, lr=0.01, epochs=5):
        self.model = model
        self.dataset = dataset.get_tensor_data()
        self.diffusion = diffusion
        self.optimiser = optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.epochs = epochs
    
    def train(self):
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for voxel in self.dataset:
                voxel = voxel.unsqueeze(0)
                noisy = self.diffusion.forward_diffusion(voxel)
                self.optimiser.zero_grad()
                output = self.model(noisy)
                loss = self.loss_fn(output, voxel)
                loss.backward()
                self.optimiser.step()
                total_loss += loss.item()
            print(f"\nEpoch {epoch+1}/{self.epochs} Loss: {total_loss/len(self.dataset):.4f}")


# Evaluation
class Evaluator:
    def __init__(self, model, dataset, diffusion):
        self.model = model
        self.dataset = dataset.get_tensor_data()
        self.diffusion = diffusion
    
    def evaluate(self):
        self.model.eval()
        with torch.no_grad():
            sample = self.dataset[0].unsqueeze(0)
            noisy = self.diffusion.forward_diffusion(sample)
            denoised = self.model(noisy)
            print("\nGenerated voxel scene shape:", denoised.shape)
            print("\nMiddle z-axis slice:\n", denoised[0,0,:,:,denoised.shape[-1]//2].numpy(), "\n")


# Main runner
def main():
    dataset = VoxelDataset(size=16, num_samples=50)
    model = VoxelDenoiser()
    diffusion = Diffusion(steps=10, beta=0.05)
    trainer = Trainer(model, dataset, diffusion, lr=0.01, epochs=5)
    trainer.train()
    evaluator = Evaluator(model, dataset, diffusion)
    evaluator.evaluate()


if __name__ == "__main__":
    main()
