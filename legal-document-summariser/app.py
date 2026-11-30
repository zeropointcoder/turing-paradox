import streamlit as st
import re
import math
from collections import Counter
import numpy as np


# Sample offline legal documents
DOCUMENTS = [
    """This Agreement is made and entered into this 24th day of January, 2026 by and between Alpha Corporation, 
    herein referred to as "the Company", and John Doe, herein referred to as "the Contractor". The Company hereby engages 
    the Contractor to perform services in accordance with the terms and conditions set forth below...""",

    """The Parties agree to the following terms: Confidential Information shall mean all technical and non-technical 
    information including patents, trade secrets, know-how, and software disclosed by one Party to the other. 
    Obligations regarding Confidential Information remain in force for a period of five years post termination...""",
]


# Text preprocessing
class Preprocessor:
    def clean_text(self, text):
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^a-zA-Z0-9\s\.\,]', '', text)
        return text.strip()

    def split_sentences(self, text):
        return re.split(r'(?<=[.!?]) +', text)

    def tokenize(self, sentence):
        return [w.lower() for w in re.findall(r'\w+', sentence)]


# TF-IDF + TextRank Summariser
class TFIDFTextRankSummariser:
    def __init__(self):
        self.preprocessor = Preprocessor()

    def compute_tf(self, sentence_tokens):
        tf = Counter(sentence_tokens)
        total = len(sentence_tokens)
        return {word: count/total for word, count in tf.items()}

    def compute_idf(self, sentences_tokens):
        idf = {}
        N = len(sentences_tokens)
        all_tokens = set(word for tokens in sentences_tokens for word in tokens)
        for word in all_tokens:
            df = sum(1 for tokens in sentences_tokens if word in tokens)
            idf[word] = math.log((N + 1)/(df + 1)) + 1  # smoothed IDF
        return idf

    def sentence_vector(self, tokens, idf):
        tf = self.compute_tf(tokens)
        return np.array([tf.get(word, 0)*idf.get(word, 0) for word in idf.keys()])

    def sentence_similarity(self, vec1, vec2):
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
            return 0
        return np.dot(vec1, vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))

    def build_similarity_matrix(self, sentences_tokens, idf):
        n = len(sentences_tokens)
        matrix = np.zeros((n, n))
        vectors = [self.sentence_vector(tokens, idf) for tokens in sentences_tokens]
        for i in range(n):
            for j in range(n):
                if i != j:
                    matrix[i][j] = self.sentence_similarity(vectors[i], vectors[j])
        return matrix

    def rank_sentences(self, matrix, eps=0.0001, d=0.85):
        n = len(matrix)
        scores = np.ones(n)
        diff = 1
        while diff > eps:
            new_scores = (1-d) + d*np.dot(matrix.T, scores)
            diff = np.sum(np.abs(new_scores - scores))
            scores = new_scores
        return scores

    def summarise(self, text, top_n=2):
        clean_text = self.preprocessor.clean_text(text)
        sentences = self.preprocessor.split_sentences(clean_text)
        sentences_tokens = [self.preprocessor.tokenize(s) for s in sentences]
        idf = self.compute_idf(sentences_tokens)
        if len(sentences) <= top_n:
            return sentences
        sim_matrix = self.build_similarity_matrix(sentences_tokens, idf)
        scores = self.rank_sentences(sim_matrix)
        ranked_sentences = [sentences[i] for i in np.argsort(scores)[::-1]]
        return ranked_sentences[:top_n]


# Streamlit App
st.set_page_config(page_title="Legal Document Summariser", layout="wide")
st.title("AI Legal Document Summariser")

st.markdown("### How it works:")
st.markdown(r"""
- **Text preprocessing:** clean text, split into sentences.
- **Tokenisation:** lowercase and extract words.
- **TF-IDF weighting:** each sentence vector weighted by word importance.
  \[
  tfidf(w, s) = tf(w, s) \cdot idf(w)
  \]
- **Sentence similarity:** cosine similarity between TF-IDF vectors.
  \[
  sim(s_i, s_j) = \frac{\vec{s_i} \cdot \vec{s_j}}{\|\vec{s_i}\|\|\vec{s_j}\|}
  \]
- **Rank sentences** using PageRank-like iterative algorithm:
  \[
  score(i) = (1-d) + d \sum_j matrix[j][i] \cdot score(j)
  \]
- Return top N sentences as summary.
""")

doc_choice = st.selectbox("Select a legal document to summarise:", range(len(DOCUMENTS)))
st.markdown("**Original Document:**")
st.write(DOCUMENTS[doc_choice])

if st.button("Generate Summary"):
    summariser = TFIDFTextRankSummariser()
    summary_sentences = summariser.summarise(DOCUMENTS[doc_choice], top_n=2)
    st.markdown("**Summary:**")
    for sent in summary_sentences:
        st.write("- " + sent)
