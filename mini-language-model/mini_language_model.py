import random
import pickle
import string


class CharDataset:
    def __init__(self, text=None):
        if text is None:
            text = (
                "Hello, this is a small UK English text dataset. "
                "It contains spelling with favourite colour, centre, "
                "theatre, and other local UK words."
            )
        self.text = text.lower()
        self.chars = sorted(list(set(self.text)))
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.idx_to_char = {i: c for i, c in enumerate(self.chars)}

    def encode(self, s):
        return [self.char_to_idx[c] for c in s if c in self.char_to_idx]

    def decode(self, indices):
        return ''.join([self.idx_to_char[i] for i in indices])


class MiniLLM:
    def __init__(self, dataset, lr=0.1):
        self.dataset = dataset
        self.vocab_size = len(dataset.chars)
        self.weights = [[random.uniform(-0.1, 0.1) for _ in range(self.vocab_size)]
                        for _ in range(self.vocab_size)]
        self.lr = lr

    def softmax(self, x):
        e_x = [2.718281828459045 ** i for i in x]
        total = sum(e_x)
        return [i / total for i in e_x]

    def train(self, epochs=1000):
        data = self.dataset.encode(self.dataset.text)
        for epoch in range(epochs):
            for i in range(len(data)-1):
                x = data[i]
                y_true = data[i+1]
                y_pred = self.softmax(self.weights[x])
                error = [y_pred[j] - (1 if j == y_true else 0) for j in range(self.vocab_size)]
                for j in range(self.vocab_size):
                    self.weights[x][j] -= self.lr * error[j]
            if (epoch + 1) % 200 == 0:
                print(f"\nEpoch {epoch+1} complete")

    def generate(self, start_char='h', length=100):
        current_idx = self.dataset.char_to_idx.get(start_char.lower(), 0)
        result = [current_idx]
        for _ in range(length-1):
            probs = self.softmax(self.weights[current_idx])
            next_idx = random.choices(range(self.vocab_size), weights=probs)[0]
            result.append(next_idx)
            current_idx = next_idx
        return self.dataset.decode(result)


if __name__ == "__main__":
    dataset = CharDataset()
    model = MiniLLM(dataset)
    model.train(epochs=1000)
    print("\nGenerated Text:\n")
    print(model.generate(start_char='h', length=200), "\n")
