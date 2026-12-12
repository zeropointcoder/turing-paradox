import argparse
import json
import math
import numpy as np
from collections import Counter, defaultdict


class UKCorpus:
    def load(self):
        texts = [
            "colour flavour organise centre programme theatre defence offence",
            "the labour party emphasised socialisation and neighbourhood cooperation",
            "travelling through the countryside is marvellous in autumn",
            "the catalogue of artefacts was analysed thoroughly",
            "he apologised for the cancelled cheque and the grey behaviour",
            "mathematics and modelling are emphasised in british education"
        ]
        return [t.lower().split() for t in texts]


class Tokeniser:
    def __init__(self, min_freq=1):
        self.min_freq = min_freq
        self.vocab = {}

    def train(self, corpus):
        counts = Counter(token for doc in corpus for token in doc)
        self.vocab = {w: i for i, (w, c) in enumerate(counts.items()) if c >= self.min_freq}

    def encode(self, text):
        return [self.vocab[w] for w in text.lower().split() if w in self.vocab]

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.vocab, f)

    def load(self, path):
        with open(path) as f:
            self.vocab = json.load(f)


class EmbeddingModel:
    def __init__(self, vocab_size, dim=32):
        self.dim = dim
        self.embeddings = np.random.randn(vocab_size, dim) * 0.01

    def train(self, encoded_corpus, epochs=50, lr=0.05):
        for _ in range(epochs):
            for doc in encoded_corpus:
                for i, target in enumerate(doc):
                    context = doc[max(0, i-2):i] + doc[i+1:i+3]
                    for ctx in context:
                        error = self.embeddings[target] - self.embeddings[ctx]
                        self.embeddings[target] -= lr * error
                        self.embeddings[ctx] += lr * error

    def similarity(self, a, b):
        va, vb = self.embeddings[a], self.embeddings[b]
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

    def save(self, path):
        np.save(path, self.embeddings)

    def load(self, path):
        self.embeddings = np.load(path)


class Evaluator:
    def nearest(self, model, token_id, top_k=3):
        sims = {}
        for i in range(len(model.embeddings)):
            sims[i] = model.similarity(token_id, i)
        return sorted(sims.items(), key=lambda x: -x[1])[1:top_k+1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--query", type=str)
    args = parser.parse_args()

    corpus = UKCorpus().load()
    tok = Tokeniser()
    tok.train(corpus)
    encoded = [tok.encode(" ".join(doc)) for doc in corpus]

    model = EmbeddingModel(len(tok.vocab))
    if args.train:
        model.train(encoded)
        tok.save("vocab.json")
        model.save("embeddings.npy")

    if args.query:
        tok.load("vocab.json")
        model.load("embeddings.npy")
        word_id = tok.vocab.get(args.query.lower())
        if word_id is None:
            print("Word not in vocabulary")
            return
        evaluator = Evaluator()
        results = evaluator.nearest(model, word_id)
        inv_vocab = {v: k for k, v in tok.vocab.items()}
        print([inv_vocab[i] for i, _ in results])


if __name__ == "__main__":
    main()
