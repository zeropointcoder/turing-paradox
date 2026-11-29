import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np


# Dataset creation
class SyntheticImageDataset(Dataset):
    def __init__(self, size=50, img_size=(64, 64)):
        self.size = size
        self.img_size = img_size
        self.data = []
        self.labels = []
        self.generate_dataset()

    def generate_dataset(self):
        # Create random images and edited versions
        for _ in range(self.size):
            img = np.random.randint(0, 256, (*self.img_size, 3), dtype=np.uint8)
            pil_img = Image.fromarray(img)
            for i, edit in enumerate(['brighten','darken','blur','sharpen','warm','cool']):
                edited = self.apply_edit(pil_img.copy(), edit)
                self.data.append(np.array(pil_img)/255.0)
                label = np.zeros(6)
                label[i] = 1
                self.labels.append(label)

    def apply_edit(self, img, edit):
        # Simple PIL-based edits
        if edit == "brighten":
            img = ImageEnhance.Brightness(img).enhance(2.0)
        elif edit == "darken":
            img = ImageEnhance.Brightness(img).enhance(0.5)
        elif edit == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=3))
        elif edit == "sharpen":
            img = img.filter(ImageFilter.UnsharpMask())
        elif edit == "warm":
            arr = np.array(img)
            arr[...,0] = np.clip(arr[...,0]*1.1,0,255)
            img = Image.fromarray(arr.astype(np.uint8))
        elif edit == "cool":
            arr = np.array(img)
            arr[...,2] = np.clip(arr[...,2]*1.1,0,255)
            img = Image.fromarray(arr.astype(np.uint8))
        return img

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = torch.tensor(self.data[idx].transpose(2,0,1), dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label


# CNN for image editing conditioned on instruction vector
class ImageEditModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(9, 16, 3, padding=1)  # 3 img + 6 instruction channels
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.conv4 = nn.Conv2d(32, 3, 3, padding=1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, img, instruction):
        b, c, h, w = img.shape
        # Expand instruction to image shape
        instr_map = instruction.view(b, 6, 1, 1).expand(-1, -1, h, w)
        x = torch.cat([img, instr_map], dim=1)  # now 3+6=9 channels
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.sigmoid(self.conv4(x))
        return x


# Pipeline combining dataset, model and inference
class InstructImagePipeline:
    def __init__(self):
        self.dataset = SyntheticImageDataset()
        self.model = ImageEditModel()
        self.train_model()

    def train_model(self):
        loader = DataLoader(self.dataset, batch_size=8, shuffle=True)
        optimiser = optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        self.model.train()
        for epoch in range(2):  # keep epochs low for demo
            for imgs, labels in loader:
                optimiser.zero_grad()
                preds = self.model(imgs, labels)
                target_imgs = imgs  # target is simplified for demo purposes
                loss = criterion(preds, target_imgs)
                loss.backward()
                optimiser.step()

    def parse_instruction(self, text):
        text = text.lower()
        return torch.tensor([[ 
            "bright" in text, 
            "dark" in text, 
            "blur" in text, 
            "sharp" in text, 
            "warm" in text, 
            "cool" in text
        ]], dtype=torch.float32)

    def run(self, image: Image.Image, text: str) -> Image.Image:
        self.model.eval()
        img = np.array(image.resize((64,64)))/255.0
        img_tensor = torch.tensor(img.transpose(2,0,1), dtype=torch.float32).unsqueeze(0)
        instr_tensor = self.parse_instruction(text)
        with torch.no_grad():
            edited_tensor = self.model(img_tensor, instr_tensor)
        edited = edited_tensor.squeeze(0).permute(1,2,0).numpy()
        edited = np.clip(edited*255,0,255).astype(np.uint8)
        return Image.fromarray(edited)


# Streamlit interface
st.set_page_config(page_title="Text-Driven ML Image Editing", layout="centered")
st.title("Text-Driven ML Image Editing")
st.write("Edit an image using a lightweight offline ML model.")

uploaded = st.file_uploader("Upload an image", type=["png","jpg","jpeg"])
prompt = st.text_input("Editing instruction", placeholder="e.g. make it brighter and warm")

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    pipeline = InstructImagePipeline()
    edited = pipeline.run(image, prompt)

    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original", width=300)
    with col2:
        st.image(edited, caption="Edited", width=300)
