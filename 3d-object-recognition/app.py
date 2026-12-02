import numpy as np
import streamlit as st
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt


class PointCloudGenerator:
    def __init__(self, points=128):
        self.points = points

    def cube(self):
        return np.random.uniform(-1, 1, (self.points, 3))

    def sphere(self):
        phi = np.random.uniform(0, np.pi, self.points)
        theta = np.random.uniform(0, 2 * np.pi, self.points)
        x = np.sin(phi) * np.cos(theta)
        y = np.sin(phi) * np.sin(theta)
        z = np.cos(phi)
        return np.stack([x, y, z], axis=1)

    def cylinder(self):
        theta = np.random.uniform(0, 2 * np.pi, self.points)
        z = np.random.uniform(-1, 1, self.points)
        x = np.cos(theta)
        y = np.sin(theta)
        return np.stack([x, y, z], axis=1)


class FeatureExtractor:
    def extract(self, cloud):
        centroid = cloud.mean(axis=0)
        distances = np.linalg.norm(cloud - centroid, axis=1)
        return np.array([
            distances.mean(),
            distances.std(),
            cloud[:, 0].var(),
            cloud[:, 1].var(),
            cloud[:, 2].var()
        ])


class DatasetBuilder:
    def __init__(self, samples_per_class=200):
        self.generator = PointCloudGenerator()
        self.extractor = FeatureExtractor()
        self.samples = samples_per_class

    def build(self):
        X, y = [], []

        for label, shape in enumerate(["cube", "sphere", "cylinder"]):
            for _ in range(self.samples):
                cloud = getattr(self.generator, shape)()
                X.append(self.extractor.extract(cloud))
                y.append(label)

        return np.array(X), np.array(y)


class ObjectClassifier:
    def __init__(self):
        self.model = SVC(kernel="rbf")

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)


class Visualiser:
    @staticmethod
    def plot_cloud(cloud):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.scatter(cloud[:, 0], cloud[:, 1], cloud[:, 2], s=10)
        ax.set_axis_off()
        return fig


def main():
    st.title("3D Object Recognition")

    builder = DatasetBuilder()
    X, y = builder.build()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    classifier = ObjectClassifier()
    classifier.train(X_train, y_train)

    accuracy = accuracy_score(y_test, classifier.predict(X_test))
    st.metric("Model accuracy", f"{accuracy:.2%}")

    shape = st.selectbox("Select object type", ["Cube", "Sphere", "Cylinder"])

    generator = PointCloudGenerator()
    cloud = getattr(generator, shape.lower())()

    features = FeatureExtractor().extract(cloud).reshape(1, -1)
    prediction = classifier.predict(features)[0]

    labels = ["Cube", "Sphere", "Cylinder"]

    st.subheader("Prediction")
    st.write(labels[prediction])

    fig = Visualiser.plot_cloud(cloud)
    st.pyplot(fig, width=500)


if __name__ == "__main__":
    main()
