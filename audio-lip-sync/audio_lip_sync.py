import argparse
import sys
import time
import numpy as np
from scipy.io import wavfile


class AudioLoader:
    def load(self, path):
        rate, signal = wavfile.read(path)
        if signal.ndim > 1:
            signal = signal.mean(axis=1)
        return rate, signal.astype(np.float32)


class FeatureExtractor:
    def frame(self, signal, rate, frame_ms=40):
        frame_len = int(rate * frame_ms / 1000)
        frames = []
        for i in range(0, len(signal) - frame_len, frame_len):
            frames.append(signal[i:i + frame_len])
        return np.array(frames)

    def spectral_features(self, frames):
        fft = np.fft.rfft(frames, axis=1)
        mag = np.abs(fft)
        mag /= np.max(mag, axis=1, keepdims=True) + 1e-6
        return mag[:, :40]  # compact feature vector

    def energy(self, frames):
        return np.sqrt(np.mean(frames ** 2, axis=1))


class TargetGenerator:
    def generate(self, energy):
        smooth = np.convolve(energy, np.ones(5) / 5, mode="same")
        norm = (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-6)
        return norm.reshape(-1, 1)


class LinearRegressionModel:
    def __init__(self, lr=0.05, epochs=500):
        self.lr = lr
        self.epochs = epochs
        self.W = None

    def train(self, X, y):
        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        self.W = np.zeros((Xb.shape[1], 1))

        for _ in range(self.epochs):
            preds = Xb @ self.W
            error = preds - y
            grad = Xb.T @ error / len(Xb)
            self.W -= self.lr * grad

    def predict(self, X):
        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        return np.clip(Xb @ self.W, 0.0, 1.0).flatten()


class ASCIIRenderer:
    ### The brackets are the “mouth”
    ### `=` characters represent predicted mouth openness
    ### Spaces represent closed mouth
    ### ========= ≈ medium openness (about 45%)
    def render(self, openness, delay=0.15):
        for o in openness:
            width = int(o * 20)
            mouth = "[" + "=" * width + " " * (20 - width) + "]"
            print(mouth, flush=True)
            time.sleep(delay)


class Pipeline:
    def __init__(self):
        self.loader = AudioLoader()
        self.extractor = FeatureExtractor()
        self.targets = TargetGenerator()
        self.model = LinearRegressionModel()
        self.renderer = ASCIIRenderer()

    def run(self, wav_path):
        rate, signal = self.loader.load(wav_path)

        frames = self.extractor.frame(signal, rate)
        features = self.extractor.spectral_features(frames)

        energy = self.extractor.energy(frames)
        targets = self.targets.generate(energy)

        self.model.train(features, targets)
        openness = self.model.predict(features)

        self.renderer.render(openness)


class App:
    def run(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--audio", required=True, help="Path to WAV file")
        args = parser.parse_args()

        Pipeline().run(args.audio)


if __name__ == "__main__":
    App().run()
