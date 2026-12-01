import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MedicalKnowledgeBase:
    def __init__(self):
        self.documents = [
            "A headache can be caused by stress, dehydration, or lack of sleep.",
            "A fever is a temporary increase in body temperature, often due to infection.",
            "Coughs can be dry or productive and may be caused by infections or allergies.",
            "Chest pain should always be assessed by a medical professional.",
            "A sore throat is often caused by viral infections and usually resolves on its own.",
            "Fatigue may result from poor sleep, stress, or underlying medical conditions.",
            "Shortness of breath can be related to asthma, infections, or heart conditions.",
            "Nausea can be caused by infections, medication side effects, or anxiety.",
            "Back pain is commonly caused by muscle strain or poor posture.",
            "Dizziness may occur due to dehydration, low blood pressure, or inner ear issues."
        ]


class TextEmbedder:
    def __init__(self):
        self.vectoriser = TfidfVectorizer(stop_words="english")

    def fit_transform(self, texts):
        return self.vectoriser.fit_transform(texts)

    def transform(self, text):
        return self.vectoriser.transform([text])


class MedicalChatbot:
    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base
        self.embedder = TextEmbedder()
        self.document_vectors = self.embedder.fit_transform(
            self.knowledge_base.documents
        )

    def respond(self, query):
        query_vector = self.embedder.transform(query)
        similarities = cosine_similarity(query_vector, self.document_vectors)
        best_match_index = similarities.argmax()
        return self.knowledge_base.documents[best_match_index]


class MedicalUI:
    def __init__(self):
        self.chatbot = MedicalChatbot(MedicalKnowledgeBase())

    def render(self):
        st.set_page_config(page_title="Medical Chatbot", layout="centered")
        st.title("🩺 Medical Chatbot")
        st.caption(
            "This tool provides general medical information only and does not replace professional advice."
        )

        user_input = st.text_input("Describe your symptom or concern:")

        if user_input:
            response = self.chatbot.respond(user_input)
            st.markdown("**Response:**")
            st.write(response)


if __name__ == "__main__":
    MedicalUI().render()
