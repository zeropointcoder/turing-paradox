import streamlit as st
import pyttsx3
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


# Voice Assistant
class VoiceAssistant:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        voices = self.engine.getProperty('voices')
        self.engine.setProperty('voice', voices[0].id)

    def speak(self, text):
        self.engine.say(text)
        self.engine.runAndWait()


# ML Model for Intent Classification
class IntentClassifier:
    def __init__(self):
        self.vectoriser = CountVectorizer()
        self.model = MultinomialNB()
        self._train_model()

    def _train_model(self):
        # Training data (small offline dataset)
        texts = [
            # Greeting
            "hello", "hi", "good morning", "hey", "hiya", "good afternoon",
            
            # Time queries
            "what time is it", "tell me the time", "current time please",
            "could you give me the time", "time now", "what's the time now",
            
            # Name queries
            "what is your name", "who are you", "may I know your name",
            "tell me your name", "your name please",
            
            # Smalltalk
            "how are you", "what's up", "how's it going",
            "how do you do", "hope you're well",
            
            # Goodbye
            "bye", "goodbye", "see you"
        ]
        labels = [
            # Greeting
            "greeting", "greeting", "greeting", "greeting", "greeting", "greeting",
            
            # Time
            "time", "time", "time", "time", "time", "time",
            
            # Name
            "name", "name", "name", "name", "name",
            
            # Smalltalk
            "smalltalk", "smalltalk", "smalltalk", "smalltalk", "smalltalk",
            
            # Goodbye
            "goodbye", "goodbye", "goodbye"
        ]
        X = self.vectoriser.fit_transform(texts)
        self.model.fit(X, labels)

    def predict_intent(self, text):
        X = self.vectoriser.transform([text])
        return self.model.predict(X)[0]


# Conversation Handler
class Conversation:
    def __init__(self):
        self.assistant = VoiceAssistant()
        self.classifier = IntentClassifier()
        self.responses = {
            "greeting": "Hello there! How can I help you today?",
            "time": lambda: f"The current time is {__import__('datetime').datetime.now().strftime('%H:%M')}.",
            "name": "I am your UK English voice companion.",
            "smalltalk": "I can hear you, but I am not sure how to respond to that.",
            "goodbye": "Goodbye! Have a lovely day!"
        }

    def interact(self, user_input):
        intent = self.classifier.predict_intent(user_input.lower())
        response = self.responses[intent]
        if callable(response):
            response = response()
        self.assistant.speak(response)
        return response


# Streamlit UI
st.set_page_config(page_title="Voice Companion", page_icon="🎤", layout="centered")
st.title("Voice Companion")
st.write("Type your command below to interact with your UK English voice assistant.")

conversation = Conversation()
user_input = st.text_input("Your message:")

if st.button("Send") and user_input.strip():
    response = conversation.interact(user_input)
    st.text_area("Assistant:", value=response, height=100, key="resp")

st.markdown("### Instructions")
st.markdown("- Type any greeting, time query, or ask the assistant's name.")
st.markdown("- Say goodbye to end the conversation.")
