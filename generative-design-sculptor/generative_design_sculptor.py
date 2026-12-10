import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


class DataGenerator:
    def __init__(self, n_samples=100, n_features=10):
        self.n_samples = n_samples
        self.n_features = n_features

    def generate(self):
        # Generate synthetic "architecture parameters" dataset
        return np.random.rand(self.n_samples, self.n_features)


class GenerativeModel:
    def __init__(self, n_components=3):
        self.n_components = n_components
        self.model = PCA(n_components=self.n_components)

    def fit(self, data):
        self.model.fit(data)

    def generate_designs(self, n_designs=5):
        # Generate new designs by sampling from principal components
        mean = np.mean(self.model.components_, axis=1)
        designs = []
        for _ in range(n_designs):
            variation = np.random.normal(scale=0.1, size=self.n_components)
            design_vector = mean + variation
            designs.append(design_vector)
        return np.array(designs)


class Evaluator:
    def evaluate(self, designs):
        # Simple evaluation: sum of features as "design score"
        scores = np.sum(designs, axis=1)
        return scores


class Visualiser:
    def plot_designs(self, designs):
        fig = plt.figure(figsize=(6, 4))
        for i, design in enumerate(designs):
            plt.plot(design, label=f'Design {i+1}')
        plt.title("Generated Architectural Designs")
        plt.xlabel("Feature Index")
        plt.ylabel("Feature Value")
        plt.legend()
        plt.tight_layout()
        plt.show()


def main():
    print("\n--- Generative Architecture Design CLI ---\n")

    data_gen = DataGenerator()
    data = data_gen.generate()

    model = GenerativeModel()
    model.fit(data)
    new_designs = model.generate_designs(n_designs=5)

    evaluator = Evaluator()
    scores = evaluator.evaluate(new_designs)

    print("\nGenerated Designs:\n", new_designs)
    print("\nDesign Scores:", scores, "\n")

    visualiser = Visualiser()
    visualiser.plot_designs(new_designs)


if __name__ == "__main__":
    main()
