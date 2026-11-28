import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ImageGenerator:
    def __init__(self, size=64):
        self.size = size
        self.colours = ["red", "green", "blue"]
        self.shapes = ["circle", "square", "triangle"]

    def generate(self):
        images, captions = [], []
        for colour in self.colours:
            for shape in self.shapes:
                img = Image.new("RGB", (self.size, self.size), "white")
                draw = ImageDraw.Draw(img)

                if shape == "circle":
                    draw.ellipse((10, 10, 54, 54), fill=colour)
                elif shape == "square":
                    draw.rectangle((10, 10, 54, 54), fill=colour)
                else:
                    draw.polygon([(32, 8), (8, 56), (56, 56)], fill=colour)

                images.append(img)
                captions.append(f"{colour} {shape}")

        return images, captions


class ImageEncoder:
    def encode(self, image):
        arr = np.asarray(image.resize((32, 32)))
        hist = np.histogram(arr, bins=32, range=(0, 256))[0]
        return hist / np.linalg.norm(hist)


class TextEncoder:
    def __init__(self):
        self.vectoriser = TfidfVectorizer()

    def fit_transform(self, texts):
        return self.vectoriser.fit_transform(texts).toarray()

    def transform(self, text):
        return self.vectoriser.transform([text]).toarray()


class MultimodalIndex:
    def __init__(self, images, captions):
        self.image_encoder = ImageEncoder()
        self.text_encoder = TextEncoder()

        self.image_vectors = np.array([self.image_encoder.encode(img) for img in images])
        self.text_vectors = self.text_encoder.fit_transform(captions)

        self.vectors = np.hstack([self.image_vectors, self.text_vectors])
        self.images = images
        self.captions = captions

    def search(self, query, top_k=3):
        query_vec = self.text_encoder.transform(query)
        pad = np.zeros((1, self.image_vectors.shape[1]))
        query_full = np.hstack([pad, query_vec])

        scores = cosine_similarity(query_full, self.vectors)[0]
        ranked = np.argsort(scores)[::-1][:top_k]

        return ranked, scores[ranked]


def main():
    st.set_page_config(page_title="Multimodal Search", layout="centered")
    st.title("Multimodal Image + Text Search")

    generator = ImageGenerator()
    images, captions = generator.generate()
    index = MultimodalIndex(images, captions)

    query = st.text_input("Enter a text query (e.g. 'red circle')")

    if query:
        results, scores = index.search(query)
        for i, score in zip(results, scores):
            st.image(images[i], width=150)
            st.caption(f"{captions[i]} — similarity: {score:.2f}")


if __name__ == "__main__":
    main()
