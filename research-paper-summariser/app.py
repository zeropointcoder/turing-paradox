import streamlit as st
from pathlib import Path
import re
import string
from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter
import numpy as np


# Text Processing
class PaperProcessor:
    def __init__(self, text: str):
        self.text = text

    def clean_text(self) -> str:
        text = self.text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\s+', ' ', text)
        return text

    def get_sentences(self) -> List[str]:
        sentences = re.split(r'(?<=[.!?]) +', self.text)
        return [s.strip() for s in sentences if s.strip()]

    def extract_citations(self) -> List[str]:
        pattern = r'\[[0-9]{1,3}\]'
        return re.findall(pattern, self.text)


# ML Summariser
class ML_Summariser:
    def __init__(self, processor: PaperProcessor, top_n: int = 3):
        self.processor = processor
        self.top_n = top_n

    def summarise(self) -> str:
        sentences = self.processor.get_sentences()
        if not sentences:
            return "No sentences found."

        # Compute TF-IDF vectors for sentences
        vectoriser = TfidfVectorizer()
        tfidf_matrix = vectoriser.fit_transform(sentences)

        # Compute similarity of each sentence to full document
        doc_vector = vectoriser.transform([' '.join(sentences)])
        scores = cosine_similarity(tfidf_matrix, doc_vector).flatten()

        # Select top-N sentences
        top_indices = np.argsort(scores)[-self.top_n:][::-1]
        summary = ' '.join([sentences[i] for i in top_indices])
        return summary


# Streamlit Interface
st.set_page_config(page_title="Paper Insight ML", layout="wide")
st.title("Paper Insight ML - AI Research Paper Summariser")

uploaded_file = st.file_uploader("Upload a research paper (.txt format)", type=["txt"])

if uploaded_file:
    text = uploaded_file.read().decode("utf-8")
    processor = PaperProcessor(text)
    summariser = ML_Summariser(processor, top_n=3)

    st.subheader("Summary")
    st.write(summariser.summarise())

    st.subheader("Extracted Citations")
    citations = processor.extract_citations()
    st.write(', '.join(citations) if citations else "No citations found.")
