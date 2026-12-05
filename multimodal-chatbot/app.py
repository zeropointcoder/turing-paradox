import streamlit as st
from PIL import Image
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.neighbors import KNeighborsClassifier
from skimage import filters


# ML Models
class TextModel:
    def __init__(self):
        # Dataset
        self.vectoriser = CountVectorizer()
        texts = [
            "I love this", "This is great", "I hate this", "This is awful",
            "What a fantastic day", "I feel amazing", "This is terrible", "I dislike this",
            "Absolutely wonderful experience", "Worst experience ever", 
            "I am very happy", "I am sad", "So excited about this", "Not good at all",
            "This made me smile", "I feel disappointed", "I am thrilled", "This is horrible",
            "I enjoy this a lot", "I cannot stand this", "Everything is perfect", "This is frustrating",
            "I am delighted", "I regret this decision", "It’s a pleasure", "I feel miserable"
        ]
        labels = [
            "positive", "positive", "negative", "negative",
            "positive", "positive", "negative", "negative",
            "positive", "negative",
            "positive", "negative", "positive", "negative",
            "positive", "negative", "positive", "negative",
            "positive", "negative", "positive", "negative",
            "positive", "negative", "positive", "negative"
        ]
        X = self.vectoriser.fit_transform(texts)
        self.model = MultinomialNB()
        self.model.fit(X, labels)

    def predict(self, text: str) -> str:
        X_test = self.vectoriser.transform([text])
        pred = self.model.predict(X_test)[0]
        return f"Text sentiment: {pred}"


class ImageModel:
    def __init__(self):
        # Synthetic image features
        # Each row: [mean, std, edge_sum], label: 'dark' or 'bright'
        np.random.seed(42)
        dark_features = np.random.normal(loc=[50, 10, 1000], scale=[5, 2, 50], size=(13, 3))
        bright_features = np.random.normal(loc=[200, 20, 500], scale=[10, 5, 50], size=(12, 3))
        X = np.vstack((dark_features, bright_features))
        y = ["dark"] * 13 + ["bright"] * 12
        self.model = KNeighborsClassifier(n_neighbors=3)
        self.model.fit(X, y)

    def extract_features(self, image: Image.Image):
        arr = np.array(image.resize((64, 64)).convert("L"))
        mean = arr.mean()
        std = arr.std()
        edges = filters.sobel(arr).sum()
        return [mean, std, edges]

    def predict(self, image: Image.Image) -> str:
        features = self.extract_features(image)
        pred = self.model.predict([features])[0]
        return f"Image is mostly {pred}."


class MultimodalChatbot:
    def __init__(self):
        self.text_model = TextModel()
        self.image_model = ImageModel()

    def interact(self, text: str = None, image: Image.Image = None):
        outputs = []
        if text:
            outputs.append(self.text_model.predict(text))
        if image:
            outputs.append(self.image_model.predict(image))
        return "\n".join(outputs)


# Streamlit Interface
st.set_page_config(page_title="Cognitive Assistant", layout="wide")
st.title("Cognitive Assistant")

st.sidebar.header("Input Options")
input_type = st.sidebar.radio("Select input type:", ["Text", "Image", "Both"])

bot = MultimodalChatbot()

user_text = None
user_image = None

if input_type in ["Text", "Both"]:
    user_text = st.text_area("Enter your message:", "")

if input_type in ["Image", "Both"]:
    user_image = st.file_uploader("Upload an image:", type=["png","jpg","jpeg"])
    if user_image:
        user_image = Image.open(user_image).convert("RGB")
        st.image(user_image, caption="Uploaded Image", width=256)

if st.button("Submit"):
    if not user_text and not user_image:
        st.warning("Please provide text or image input.")
    else:
        response = bot.interact(user_text, user_image)
        # Colour coding predictions
        coloured_lines = []
        for line in response.split("\n"):
            if "positive" in line:
                coloured_lines.append(f"<span style='color:green'>{line}</span>")
            elif "negative" in line:
                coloured_lines.append(f"<span style='color:red'>{line}</span>")
            elif "bright" in line:
                coloured_lines.append(f"<span style='color:goldenrod'>{line}</span>")
            elif "dark" in line:
                coloured_lines.append(f"<span style='color:navy'>{line}</span>")
            else:
                coloured_lines.append(line)
        st.markdown("<br>".join(coloured_lines), unsafe_allow_html=True)
