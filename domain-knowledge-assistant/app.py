import streamlit as st
from typing import Dict, List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


# Knowledge Base
class KnowledgeBase:
    def __init__(self):
        self.data = self._load_data()
        self.topics = list(self.data.keys())
        self._train_model()

    def _load_data(self) -> Dict[str, str]:
        # Predefined knowledge
        return {
            "machine learning": "Machine learning is a field that uses statistical techniques to give computers the ability to learn from data.",
            "python": "Python is a high-level, interpreted programming language known for its readability and simplicity.",
            "neural network": "A neural network is a computational model inspired by the human brain's interconnected neurons.",
            "support vector machine": "SVMs are supervised learning models for classification and regression analysis.",
            "decision tree": "A decision tree is a flowchart-like structure used for making decisions based on feature splits.",
            "random forest": "Random forests are ensembles of decision trees used to improve predictive performance.",
            "k-nearest neighbours": "KNN is a simple algorithm that classifies data points based on the labels of nearest neighbours.",
            "logistic regression": "Logistic regression is used for binary classification problems using a logistic function.",
            "linear regression": "Linear regression models the relationship between a dependent variable and one or more independent variables.",
            "clustering": "Clustering groups similar data points together without pre-existing labels.",
            "principal component analysis": "PCA reduces the dimensionality of data while preserving variance.",
            "natural language processing": "NLP is the study of how computers can understand and generate human language.",
            "tokenization": "Tokenization is the process of splitting text into meaningful units such as words or sentences.",
            "stemming": "Stemming reduces words to their root forms to simplify text processing.",
            "lemmatization": "Lemmatization reduces words to their dictionary forms considering context.",
            "bag of words": "Bag of Words represents text as a set of word counts, ignoring grammar and order.",
            "tf-idf": "TF-IDF reflects how important a word is to a document relative to a collection of documents.",
            "overfitting": "Overfitting occurs when a model learns training data too well and fails to generalise.",
            "underfitting": "Underfitting happens when a model is too simple to capture patterns in the data.",
            "gradient descent": "Gradient descent is an optimisation algorithm used to minimise a function iteratively.",
            "deep learning": "Deep learning uses neural networks with multiple layers to model complex patterns.",
            "convolutional neural network": "CNNs are neural networks particularly effective for processing images.",
            "recurrent neural network": "RNNs are neural networks designed for sequential data like text or time series.",
            "reinforcement learning": "Reinforcement learning is training agents to make sequences of decisions through rewards.",
            "feature engineering": "Feature engineering is the process of creating input variables that improve model performance."
        }

    def _train_model(self):
        # Treat topic names as labels, descriptions as documents
        documents = list(self.data.values())
        labels = list(self.data.keys())
        self.vectoriser = TfidfVectorizer()
        X = self.vectoriser.fit_transform(documents)
        self.model = MultinomialNB()
        self.model.fit(X, labels)

    def query(self, text: str) -> str:
        X_test = self.vectoriser.transform([text])
        prediction = self.model.predict(X_test)[0]
        return self.data.get(prediction, "No information available for this query.")


# Streamlit UI
class KnowledgeAssistantUI:
    def __init__(self):
        self.kb = KnowledgeBase()
        self._setup_ui()

    def _setup_ui(self):
        st.set_page_config(page_title="Expert Knowledge Assistant", layout="centered")
        st.title("Expert Knowledge Assistant")
        st.write("Ask questions about predefined technical topics.")
        user_query = st.text_input("Enter your query:")
        if user_query:
            response = self.kb.query(user_query)
            st.success(response)


if __name__ == "__main__":
    KnowledgeAssistantUI()
