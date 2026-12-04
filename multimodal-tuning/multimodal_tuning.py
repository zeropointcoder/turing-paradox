import argparse
import math
import random
from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


@dataclass
class Config:
    image_size: int = 32
    embed_dim: int = 64
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    device: str = "cpu"


class SyntheticMultimodalDataset(Dataset):
    def __init__(self, size: int, image_size: int):
        self.size = size
        self.image_size = image_size
        self.colours = ["red", "blue", "green"]
        self.shapes = ["square", "circle"]

    def __len__(self):
        return self.size

    def _draw_image(self, colour: str, shape: str):
        img = torch.zeros(3, self.image_size, self.image_size)
        colour_map = {
            "red": torch.tensor([1.0, 0.0, 0.0]),
            "green": torch.tensor([0.0, 1.0, 0.0]),
            "blue": torch.tensor([0.0, 0.0, 1.0]),
        }
        c = colour_map[colour].view(3, 1, 1)
        if shape == "square":
            img[:, 8:24, 8:24] = c
        else:
            for y in range(self.image_size):
                for x in range(self.image_size):
                    if (x - 16) ** 2 + (y - 16) ** 2 < 8 ** 2:
                        img[:, y, x] = c.squeeze()
        return img

    def __getitem__(self, idx):
        colour = random.choice(self.colours)
        shape = random.choice(self.shapes)
        text = f"{colour} {shape}"
        image = self._draw_image(colour, shape)
        return image, text


class TextEncoder(nn.Module):
    def __init__(self, vocab: List[str], embed_dim: int):
        super().__init__()
        self.vocab = vocab
        self.embedding = nn.Embedding(len(vocab), embed_dim)

    def forward(self, texts: List[str]):
        indices = []
        for t in texts:
            tokens = t.split()
            idxs = [self.vocab.index(tok) for tok in tokens]
            indices.append(torch.tensor(idxs))
        embedded = [self.embedding(i).mean(dim=0) for i in indices]
        return torch.stack(embedded)


class ImageEncoder(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, embed_dim),
        )

    def forward(self, x):
        return self.net(x)


class CLIPLikeModel(nn.Module):
    def __init__(self, vocab: List[str], embed_dim: int):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab, embed_dim)

    def forward(self, images, texts):
        img_emb = self.image_encoder(images)
        txt_emb = self.text_encoder(texts)
        img_emb = img_emb / img_emb.norm(dim=1, keepdim=True)
        txt_emb = txt_emb / txt_emb.norm(dim=1, keepdim=True)
        return img_emb, txt_emb


class Trainer:
    def __init__(self, model, config: Config):
        self.model = model
        self.cfg = config
        self.loss_fn = nn.CrossEntropyLoss()
        self.opt = optim.Adam(model.parameters(), lr=config.lr)

    def train(self, loader):
        self.model.train()
        for epoch in range(self.cfg.epochs):
            total_loss = 0.0
            for images, texts in loader:
                images = images.to(self.cfg.device)
                logits_img, logits_txt = self.model(images, list(texts))
                logits = logits_img @ logits_txt.T
                labels = torch.arange(len(images))
                loss = (self.loss_fn(logits, labels) +
                        self.loss_fn(logits.T, labels)) / 2
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total_loss += loss.item()
            print(f"\nEpoch {epoch+1}: loss={total_loss:.4f}")
            
        print("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    cfg = Config(epochs=args.epochs)
    vocab = ["red", "green", "blue", "square", "circle"]

    dataset = SyntheticMultimodalDataset(512, cfg.image_size)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    model = CLIPLikeModel(vocab, cfg.embed_dim)
    trainer = Trainer(model, cfg)
    trainer.train(loader)


if __name__ == "__main__":
    main()
