import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from itertools import combinations
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression


# Tiny offline synthetic dataset for training
TRAIN_DATA = [
    ("Alice went to London", ["Alice", "London"]),
    ("Bob works at Google", ["Bob", "Google"]),
    ("Charlie visited Paris and Berlin", ["Charlie", "Paris", "Berlin"]),
    ("Microsoft hired Eve", ["Microsoft", "Eve"]),
    ("Tesla opened a new office in New York", ["Tesla", "New York"]),
]


class TextProcessor:
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000)
        self.vectoriser = DictVectorizer(sparse=False)
        self._train_model()

    def _extract_features(self, sentence_words):
        features = []
        for i, word in enumerate(sentence_words):
            feat = {
                "word": word,
                "is_capitalised": word[0].isupper(),
                "prefix-1": word[0],
                "suffix-1": word[-1],
                "prev_word": "" if i==0 else sentence_words[i-1],
                "next_word": "" if i==len(sentence_words)-1 else sentence_words[i+1]
            }
            features.append(feat)
        return features

    def _train_model(self):
        X, y = [], []
        for sentence, entities in TRAIN_DATA:
            words = sentence.split()
            features = self._extract_features(words)
            labels = [1 if w in entities else 0 for w in words]
            X.extend(features)
            y.extend(labels)
        X_vec = self.vectoriser.fit_transform(X)
        self.model.fit(X_vec, y)

    def extract_entities(self, text):
        entities = set()
        for sentence in text.split("."):
            words = sentence.strip().split()
            if not words:
                continue
            features = self._extract_features(words)
            X_vec = self.vectoriser.transform(features)
            preds = self.model.predict(X_vec)
            for word, pred in zip(words, preds):
                if pred == 1:
                    entities.add(word)
        return list(entities)

    def get_sentences(self, text):
        return [s.strip() for s in text.split(".") if s.strip()]


class GraphGenerator:
    def __init__(self):
        self.graph = nx.Graph()

    def build_graph(self, entities, sentences):
        # Add all entities as nodes first
        self.graph.add_nodes_from(entities)

        # Build co-occurrence edges
        cooccurrence = {}
        for sent in sentences:
            sent_entities = [e for e in entities if e in sent]
            for e1, e2 in combinations(sent_entities, 2):
                pair = tuple(sorted([e1, e2]))
                cooccurrence[pair] = cooccurrence.get(pair, 0) + 1

        # Add edges with weights
        for (e1, e2), w in cooccurrence.items():
            self.graph.add_edge(e1, e2, weight=w)

    def draw_graph(self):
        plt.figure(figsize=(8, 6))
        if len(self.graph.nodes) == 0:
            st.warning("Graph is empty. No entities detected.")
            return

        pos = nx.spring_layout(self.graph) if len(self.graph.nodes) > 1 else {list(self.graph.nodes)[0]: (0, 0)}
        nx.draw(self.graph, pos, with_labels=True, node_size=2000, node_color='skyblue', font_size=10)

        # Only draw edge labels if edges exist
        if self.graph.edges:
            labels = nx.get_edge_attributes(self.graph, 'weight')
            nx.draw_networkx_edge_labels(self.graph, pos, edge_labels=labels)

        st.pyplot(plt)


class KnowledgeGraphApp:
    def __init__(self):
        self.processor = TextProcessor()
        self.generator = GraphGenerator()

    def run(self):
        st.title("ML Knowledge Graph Generator")
        st.markdown("Generate a knowledge graph from text using an ML NER.")
        text_input = st.text_area("Paste your document text here", height=200)
        if st.button("Generate Graph") and text_input.strip():
            entities = self.processor.extract_entities(text_input)
            if not entities:
                st.warning("No entities detected. Ensure text contains proper nouns or organisations.")
                return
            sentences = self.processor.get_sentences(text_input)
            self.generator.build_graph(entities, sentences)
            st.success("Graph generated successfully!")
            self.generator.draw_graph()
            st.write("Entities detected:", entities)


if __name__ == "__main__":
    app = KnowledgeGraphApp()
    app.run()
