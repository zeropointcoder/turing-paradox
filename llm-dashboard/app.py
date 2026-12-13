import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ML model for intent classification
class IntentClassifier:
    def __init__(self):
        # Small offline dataset
        self.data = [
            ("hello", "greeting"), ("hi", "greeting"), ("hey", "greeting"),
            ("good morning", "greeting"), ("good afternoon", "greeting"),
            ("hiya", "greeting"), ("greetings", "greeting"), ("yo", "greeting"),
            ("bye", "farewell"), ("goodbye", "farewell"), ("see you", "farewell"),
            ("farewell", "farewell"), ("catch you later", "farewell"),
            ("take care", "farewell"), ("later", "farewell"),
            ("ai", "ai_info"), ("artificial intelligence", "ai_info"),
            ("what is ai", "ai_info"), ("explain artificial intelligence", "ai_info"),
            ("applications of ai", "ai_info"),
            ("ml", "ml_info"), ("machine learning", "ml_info"),
            ("what is ml", "ml_info"), ("explain machine learning", "ml_info"),
            ("applications of ml", "ml_info"), ("ml algorithms", "ml_info"),
            ("supervised learning", "ml_info"), ("unsupervised learning", "ml_info"),
            ("predictive modelling", "ml_info"), ("data-driven predictions", "ml_info")
        ]
        self.prompts, self.labels = zip(*self.data)
        # Create ML pipeline
        self.model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression())
        ])
        self.model.fit(self.prompts, self.labels)
        # Predefined responses
        self.responses = {
            "greeting": "Hello! How can I assist you today?",
            "farewell": "Goodbye! Have a great day!",
            "ai_info": "Artificial Intelligence (AI) allows machines to mimic human intelligence.",
            "ml_info": "Machine Learning (ML) is a subset of AI focusing on data-driven predictions."
        }

    def query(self, prompt: str) -> str:
        pred = self.model.predict([prompt])[0]
        return self.responses.get(pred, "I'm not sure about that. Please try another query.")


# Streamlit dashboard
class LLMDashboard:
    def __init__(self):
        self.model = IntentClassifier()

    def run(self):
        st.set_page_config(page_title="Local ML LLM", layout="wide")
        st.title("Local ML LLM Dashboard")
        st.markdown("### Ask the Local ML LLM a Question")
        user_input = st.text_input("Enter your prompt:", "")
        if user_input:
            response = self.model.query(user_input)
            st.markdown("**Response:**")
            st.info(response)


if __name__ == "__main__":
    LLMDashboard().run()
