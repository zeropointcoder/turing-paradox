import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# FAQ Dataset
FAQ_DATA = {
    "What is your portfolio about?": "My portfolio showcases projects in AI, ML, and web development.",
    "How can I contact you?": "You can email me directly.",
    "Which technologies do you use?": "I primarily use Python, Streamlit, and various AI/ML libraries.",
    "Can I collaborate with you?": "Yes! Feel free to reach out for collaboration opportunities.",
    "Where can I see your projects?": "All projects are listed in the portfolio section of my website.",
    "Do you have experience with natural language processing?": "Yes, I have worked on several NLP projects including chatbots and text classification.",
    "Do you work with computer vision?": "I have experience with image classification, object detection, and other CV tasks.",
    "Which machine learning algorithms do you use?": "I commonly use regression, classification, clustering, and deep learning techniques.",
    "Do you have any web development projects?": "Yes, I have built interactive web apps using Streamlit and Flask.",
    "What is your favourite AI project?": "I particularly enjoyed building a chatbot that answers portfolio-related questions.",
    "Do you provide tutorials or learning resources?": "Yes, I share tutorials and project explanations on my blog and GitHub.",
    "Can you explain your project workflow?": "My workflow usually involves problem definition, data collection, model building, and deployment.",
    "Which programming languages do you know?": "I mainly use Python but also have experience with JavaScript and SQL.",
    "Do you use cloud services?": "Mostly local environments, but I am familiar with AWS and GCP.",
    "Do you participate in AI competitions?": "Yes, I have participated in several Kaggle competitions and hackathons.",
    "Can you handle large datasets?": "Yes, I use efficient data processing techniques with Pandas, NumPy, and Dask when needed.",
    "Do you use version control?": "I use Git and GitHub for all my projects and collaborations.",
    "How do you evaluate your ML models?": "I use standard metrics like accuracy, F1-score, precision, recall, and cross-validation.",
    "Do you implement deep learning models?": "Yes, I have experience with PyTorch for building neural networks.",
    "Are your projects open-source?": "Most of my projects are open-source and available on my GitHub.",
    "Do you provide project documentation?": "Yes, each project comes with detailed readme files and explanations.",
    "Do you follow coding standards?": "I adhere to PEP-8 for Python and best practices for clean, maintainable code.",
    "Can I suggest a project idea?": "Absolutely! I welcome ideas for collaborations or personal projects.",
    "Do you automate your workflows?": "Yes, I automate repetitive tasks using scripts and Python pipelines.",
    "How often do you update your portfolio?": "I update my portfolio regularly as I complete new projects."
}


# ML-based FAQ Bot
class FAQBot:
    def __init__(self, faq_data):
        self.faq_data = faq_data
        self.questions = list(faq_data.keys())
        self.vectoriser = TfidfVectorizer()
        self.embeddings = self.vectoriser.fit_transform(self.questions)  # ML feature extraction

    def preprocess(self, text):
        return text.lower().strip()

    def get_answer(self, query, threshold=0.3):
        query_proc = self.preprocess(query)
        query_vec = self.vectoriser.transform([query_proc])
        sims = cosine_similarity(query_vec, self.embeddings)[0]
        best_idx = np.argmax(sims)
        if sims[best_idx] >= threshold:
            return self.faq_data[self.questions[best_idx]]
        return "Sorry, I do not have an answer for that question."


# Streamlit Interface
class StreamlitInterface:
    def __init__(self, bot):
        self.bot = bot

    def run(self):
        st.set_page_config(page_title="AI Portfolio FAQ Bot", page_icon="🤖")
        st.title("AI Portfolio FAQ Bot")
        st.write("Ask any question about my portfolio and get intelligent answers.")
        user_input = st.text_input("Your Question:")
        if user_input:
            answer = self.bot.get_answer(user_input)
            st.success(answer)


# Run
if __name__ == "__main__":
    faq_bot = FAQBot(FAQ_DATA)
    interface = StreamlitInterface(faq_bot)
    interface.run()
