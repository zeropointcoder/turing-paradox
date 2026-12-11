import streamlit as st
import numpy as np
import cv2


# Synthetic Vision Dataset
class SyntheticVisionDataset:
    def __init__(self, img_size=128, num_samples=40):
        self.img_size = img_size
        self.num_samples = num_samples
        self.data, self.labels = self._generate()

    def _generate(self):
        data, labels = [], []
        for _ in range(self.num_samples):
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            x, y = np.random.randint(20, self.img_size-20, size=2)
            cv2.circle(img, (x, y), 5, (0, 255, 0), -1)  # green target
            data.append(img)
            labels.append([x / self.img_size, y / self.img_size])
        return np.array(data), np.array(labels)


# Vision Model
class VisionArmModel:
    def __init__(self, input_size=192):  # 8x8x3 downsample
        self.weights = np.random.randn(input_size, 2) * 0.05

    def img_to_features(self, img):
        small = cv2.resize(img, (8, 8))
        return small.flatten() / 255.0

    def predict(self, img):
        features = self.img_to_features(img)
        coords = features @ self.weights
        return np.clip(coords, 0, 1)

    def train(self, images, labels, lr=0.05, epochs=20):
        for _ in range(epochs):
            for img, label in zip(images, labels):
                features = self.img_to_features(img)
                pred = features @ self.weights
                error = pred - label
                grad = np.outer(features, error)
                self.weights -= lr * grad


# Two-Link Arm
class TwoLinkArm:
    def __init__(self, length1=40, length2=35, base=(64, 64)):
        self.l1 = length1
        self.l2 = length2
        self.base = base

    def inverse_kinematics(self, x, y):
        dx, dy = x - self.base[0], y - self.base[1]
        d = np.hypot(dx, dy)
        
        # limit distance to reachable workspace while preserving direction
        max_reach = self.l1 + self.l2 - 1e-6
        if d > max_reach:
            dx *= max_reach / d
            dy *= max_reach / d
            d = max_reach
        d = max(d, 1e-6)  # avoid div by zero

        # angle calculations
        cos_a = np.clip((self.l1**2 + d**2 - self.l2**2) / (2 * self.l1 * d), -1, 1)
        a = np.arccos(cos_a)
        b = np.arctan2(dy, dx)
        theta1 = b - a

        cos_theta2 = np.clip((self.l1**2 + self.l2**2 - d**2) / (2 * self.l1 * self.l2), -1, 1)
        theta2 = np.arccos(cos_theta2)
        
        return theta1, theta2

    def draw(self, canvas, target):
        theta1, theta2 = self.inverse_kinematics(*target)

        x1 = int(self.base[0] + self.l1 * np.cos(theta1))
        y1 = int(self.base[1] + self.l1 * np.sin(theta1))

        x2 = int(x1 + self.l2 * np.cos(theta1 + theta2))
        y2 = int(y1 + self.l2 * np.sin(theta1 + theta2))

        cv2.line(canvas, self.base, (x1, y1), (255, 255, 255), 2)
        cv2.line(canvas, (x1, y1), (x2, y2), (255, 255, 255), 2)
        cv2.circle(canvas, self.base, 4, (255, 0, 0), -1)
        cv2.circle(canvas, (x2, y2), 4, (0, 0, 255), -1)


# Streamlit UI
st.title("Visionary Arm Control")

# Session State
if "dataset" not in st.session_state:
    st.session_state.dataset = SyntheticVisionDataset()

if "model" not in st.session_state:
    st.session_state.model = VisionArmModel()

dataset = st.session_state.dataset
model = st.session_state.model
arm = TwoLinkArm()

# Train Button
if st.button("Train Model"):
    model.train(dataset.data, dataset.labels)
    st.success("Model trained!")

# Test Image Slider
idx = st.slider("Test Image", 0, len(dataset.data)-1, 0)
img = dataset.data[idx]
true_xy = dataset.labels[idx]
pred_xy = model.predict(img)

# Convert normalised coords to pixels
true_target = (int(true_xy[0] * 128), int(true_xy[1] * 128))
pred_target = (int(pred_xy[0] * 128), int(pred_xy[1] * 128))

# Draw Arm and Targets
canvas = img.copy()
arm.draw(canvas, pred_target)
cv2.circle(canvas, true_target, 5, (0, 255, 0), -1)   # green = true
cv2.circle(canvas, pred_target, 5, (0, 255, 255), -1)  # yellow = predicted

st.image(canvas, caption="Arm reaching predicted target", width=350)

# Prediction Info
error = np.linalg.norm(np.array(pred_xy) - np.array(true_xy))
st.write(f"Prediction error (normalised): {error:.3f}")
st.write(f"Ground truth coordinates (pixels): {true_target}")
st.write(f"Predicted coordinates (pixels): {pred_target}")

# Visual guide
st.markdown(
    """
**Visual guide:**

🟢 Green circle = true target (ground truth)  
🟡 Yellow circle = predicted target from vision model  
➖ White lines = robotic arm (trying to reach predicted target)
"""
)

st.info("Tip: Click 'Train Model' first, then use the slider to test different targets.")
