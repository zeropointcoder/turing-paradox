import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd
import numpy as np


# Expanded offline UX feedback dataset
class UXDataset:
    def __init__(self):
        self.data = pd.DataFrame({
            'feedback': [
                'The interface is intuitive and easy to use',
                'I find the navigation confusing and slow',
                'Excellent layout and responsive design',
                'Too many pop-ups make the experience annoying',
                'Colours are appealing and readable',
                'Buttons are not aligned properly',
                'Fast loading and smooth transitions',
                'Content is cluttered and hard to follow',
                'Love the minimalistic approach',
                'Menus are inconsistent across pages',
                'The search function is very helpful',
                'Icons are unclear and misleading',
                'Forms are easy to fill out',
                'The app crashes frequently',
                'Loading time is fast and smooth',
                'Navigation menus are confusing',
                'Typography is clear and readable',
                'Pop-ups interrupt workflow',
                'I enjoy the dark mode theme',
                'Error messages are not descriptive'
            ],
            'sentiment': [
                'positive','negative','positive','negative','positive',
                'negative','positive','negative','positive','negative',
                'positive','negative','positive','negative','positive',
                'negative','positive','negative','positive','negative'
            ]
        })

    def get_data(self):
        return self.data['feedback'], self.data['sentiment']


# Text classification model
class UXSentimentModel:
    def __init__(self):
        self.vectoriser = CountVectorizer()
        self.tfidf = TfidfTransformer()
        self.clf = MultinomialNB()
        self.pipeline = Pipeline([
            ('vect', self.vectoriser),
            ('tfidf', self.tfidf),
            ('clf', self.clf)
        ])

    def train(self, X_train, y_train):
        self.pipeline.fit(X_train, y_train)
        self.feature_names = np.array(self.vectoriser.get_feature_names_out())
        self.class_log_probs = self.clf.feature_log_prob_

    def evaluate(self, X_test, y_test):
        preds = self.pipeline.predict(X_test)
        return classification_report(y_test, preds, output_dict=True, zero_division=0)

    def predict(self, texts):
        return self.pipeline.predict(texts)

    def highlight_words(self, text, threshold=0.1):
        words = text.lower().split()
        highlights = []
        for word in words:
            if word in self.feature_names:
                idx = np.where(self.feature_names == word)[0][0]
                pos_prob = self.class_log_probs[1][idx]
                neg_prob = self.class_log_probs[0][idx]
                if abs(pos_prob - neg_prob) < threshold:
                    continue  # Skip words with small probability difference
                if pos_prob > neg_prob:
                    highlights.append((word, 'positive'))
                else:
                    highlights.append((word, 'negative'))
        return highlights


# Streamlit UI
def main():
    st.title("UX Feedback Sentiment Analyser")
    st.markdown("Analyse UX feedback to determine sentiment and highlight positive/negative words.")

    dataset = UXDataset()
    X, y = dataset.get_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    model = UXSentimentModel()
    model.train(X_train, y_train)
    report = model.evaluate(X_test, y_test)

    st.subheader("Model Evaluation")
    st.write(pd.DataFrame(report).transpose())

    st.subheader("Test Your Feedback")
    user_input = st.text_area("Enter UX feedback here:")

    if st.button("Analyse") and user_input:
        prediction = model.predict([user_input])[0]
        st.write(f"Predicted sentiment: **{prediction}**")

        highlights = model.highlight_words(user_input)
        if highlights:
            pos_words = [w for w, s in highlights if s=='positive']
            neg_words = [w for w, s in highlights if s=='negative']
            if pos_words:
                st.markdown(f"✅ Positive words: {', '.join(pos_words)}")
            if neg_words:
                st.markdown(f"⚠️ Negative words: {', '.join(neg_words)}")
        else:
            st.write("No recognisable words found in model vocabulary.")


if __name__ == "__main__":
    main()
