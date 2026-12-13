import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Corpus:
    def __init__(self, texts):
        self.texts = texts


class Vectoriser:
    def __init__(self):
        self.vectoriser = TfidfVectorizer()

    def transform(self, text):
        return self.vectoriser.transform(text)

    def fit_transform(self, corpus):
        return self.vectoriser.fit_transform(corpus.texts)


class SearchEngine:
    def __init__(self, corpus_vectors, corpus_texts, vectoriser):
        self.vectoriser = vectoriser
        self.vectors = corpus_vectors
        self.texts = corpus_texts

    def query(self, text):
        query_vec = self.vectoriser.transform([text])
        similarities = cosine_similarity(query_vec, self.vectors).flatten()
        idx = np.argmax(similarities)
        return self.texts[idx], similarities[idx]


# Streamlit Interface
st.set_page_config(page_title="Intelligent Search", layout="wide")
st.title("Intelligent Search Assistant")

# Sample offline dataset
sample_texts = [
    "Artificial intelligence is the simulation of human intelligence processes by machines.",
    "Machine learning allows systems to learn and improve from experience without being explicitly programmed.",
    "Deep learning is a subset of machine learning involving neural networks with representation learning.",
    "Natural language processing enables computers to understand and respond to human language.",
    "Data science combines domain expertise, programming skills, and knowledge of mathematics and statistics."
]

corpus = Corpus(sample_texts)
vectoriser = Vectoriser()
vectors = vectoriser.fit_transform(corpus)
search_engine = SearchEngine(vectors, corpus.texts, vectoriser)

# User input
user_query = st.text_input("Enter your question:")
if user_query:
    result, score = search_engine.query(user_query)
    st.write(f"**Best Match:** {result}")
    st.write(f"**Similarity Score:** {score:.3f}")
