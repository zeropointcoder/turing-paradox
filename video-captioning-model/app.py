import streamlit as st
import cv2
import torch
import torch.nn as nn
import numpy as np
from typing import List
from PIL import Image


# Model Classes
class VideoFrameExtractor:
    def __init__(self, num_frames: int = 10):
        self.num_frames = num_frames

    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        indices = np.linspace(0, total_frames-1, self.num_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (64, 64))  # smaller for CNN
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        cap.release()
        return frames


class FrameFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1,1))
        )

    def forward(self, frames: torch.Tensor):
        batch_size, _, _, _ = frames.shape
        x = self.cnn(frames)
        x = x.view(batch_size, -1)
        return x


class CaptionGenerator(nn.Module):
    def __init__(self, feature_dim=32, hidden_dim=64, vocab_size=15, seq_len=5):
        super().__init__()
        self.rnn = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.seq_len = seq_len
        self.word_map = ["a", "the", "is", "in", "on", "man", "woman", "child", 
                         "dog", "cat", "playing", "running", "walking", "sitting", "outside"]
        # Seed for deterministic weights
        torch.manual_seed(42)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            else:
                nn.init.zeros_(p)

    def forward(self, features: torch.Tensor):
        features = features.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.rnn(features)
        out = self.fc(out)
        return out

    def generate_caption(self, features: torch.Tensor) -> str:
        self.eval()
        with torch.no_grad():
            out = self.forward(features)
            # Argmax and remove immediate repeats
            indices = torch.argmax(out, dim=2)[0].tolist()
            cleaned = [indices[0]]
            for i in indices[1:]:
                if i != cleaned[-1]:
                    cleaned.append(i)
            words = [self.word_map[i] for i in cleaned]
            return " ".join(words)


class VideoCaptioner:
    def __init__(self):
        self.frame_extractor = VideoFrameExtractor()
        self.feature_extractor = FrameFeatureExtractor()
        self.caption_generator = CaptionGenerator()
        self.device = torch.device("cpu")
        self.feature_extractor.to(self.device)
        self.caption_generator.to(self.device)

    def process(self, video_path: str) -> str:
        frames = self.frame_extractor.extract_frames(video_path)
        frames_tensor = torch.tensor(np.array(frames)/255.0, dtype=torch.float32).permute(0,3,1,2).to(self.device)
        features = self.feature_extractor(frames_tensor)
        caption = self.caption_generator.generate_caption(features)
        return caption


# Streamlit UI
st.title("Vision Voice: Video Captioning (ML)")
st.markdown("Upload a video file and get an automated ML-generated caption.")

uploaded_file = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
if uploaded_file is not None:
    temp_path = f"temp_video.{uploaded_file.name.split('.')[-1]}"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    captioner = VideoCaptioner()
    caption = captioner.process(temp_path)

    st.video(temp_path, format="video/mp4", start_time=0, width=480)
    st.markdown(f"**Generated Caption:** {caption}")

    import os
    os.remove(temp_path)
