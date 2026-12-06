import streamlit as st
import traceback
import ast
import pickle
import os
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Paths for persistence
DATA_PATH = "correctness_data.pkl" # Generated automatically
MODEL_PATH = "correctness_model.pkl" # Generated automatically


# Code Executor
class CodeExecutor:
    def __init__(self):
        self.history = []

    def run_code(self, code: str):
        result = None
        error = None
        try:
            local_vars = {}
            exec(code, {}, local_vars)
            result = local_vars.get("result", None)
        except Exception:
            error = traceback.format_exc()

        # History log
        self.history.append({
            "code": code,
            "result": result,
            "error": error
        })

        return result, error


# Result Verifier
class ResultVerifier:
    def verify(self, result, expected):
        if expected is None or expected.strip() == "":
            return None
        try:
            expected_val = ast.literal_eval(expected)
        except Exception:
            expected_val = expected.strip()
        return result == expected_val


# Dataset
class CorrectnessDataset:
    def __init__(self, path=DATA_PATH):
        self.path = path
        self.samples = []
        self._load()

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path, "rb") as f:
                self.samples = pickle.load(f)

    def save(self):
        with open(self.path, "wb") as f:
            pickle.dump(self.samples, f)

    def add_sample(self, code, expected, is_correct):
        self.samples.append({
            "code": code,
            "expected": expected,
            "label": is_correct
        })
        self.save()

    def get_data(self):
        if not self.samples:
            return [], []
        texts = [
            s["code"] + " EXPECTED " + str(s["expected"])
            for s in self.samples
        ]
        labels = [s["label"] for s in self.samples]
        return texts, labels


# ML Predictor
class CodeCorrectnessPredictor:
    def __init__(self, dataset: CorrectnessDataset):
        self.dataset = dataset
        self.vectoriser = CountVectorizer(ngram_range=(1, 2))
        self.model = MultinomialNB()
        self.trained = False
        self.accuracy = None

        if os.path.exists(MODEL_PATH):
            self._load_model()
        else:
            self.train()

    def train(self):
        X_text, y = self.dataset.get_data()

        if len(set(y)) < 2 or len(X_text) < 10:
            self.trained = False
            return

        X = self.vectoriser.fit_transform(X_text)
        y = np.array(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )

        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, preds)

        self.trained = True
        self._save_model()

    def predict(self, code, expected):
        if not self.trained:
            return None
        text = code + " EXPECTED " + str(expected)
        X = self.vectoriser.transform([text])
        return self.model.predict(X)[0]

    def _save_model(self):
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "vectoriser": self.vectoriser,
                "model": self.model,
                "accuracy": self.accuracy
            }, f)

    def _load_model(self):
        with open(MODEL_PATH, "rb") as f:
            data = pickle.load(f)
            self.vectoriser = data["vectoriser"]
            self.model = data["model"]
            self.accuracy = data["accuracy"]
            self.trained = True


# Agent
class LLMCodeAgent:
    def __init__(self):
        self.executor = CodeExecutor()
        self.verifier = ResultVerifier()
        self.dataset = CorrectnessDataset()
        self.ml = CodeCorrectnessPredictor(self.dataset)

    def process(self, code, expected):
        result, error = self.executor.run_code(code)

        verified = None
        is_correct = False

        if expected:
            if error is None:
                verified = self.verifier.verify(result, expected)
                is_correct = verified is True
            else:
                verified = False

            # Add to dataset
            self.dataset.add_sample(code, expected, is_correct)

            # Retrain periodically
            if len(self.dataset.samples) % 5 == 0:
                self.ml.train()

        prediction = self.ml.predict(code, expected) if expected else None

        return result, error, verified, prediction


# Streamlit UI
st.set_page_config(page_title="Code Correctness ML Agent", layout="wide")

if "agent" not in st.session_state:
    st.session_state.agent = LLMCodeAgent()

agent = st.session_state.agent

st.title("Code Execution & Correctness Verification Agent")

st.markdown("""
Enter Python code below (assign output to variable `result`) and optionally provide the expected output.
The system will:
1. Execute the code
2. Verify the output
3. Predict correctness using ML
4. Keep execution history
""")

code_input = st.text_area(
    "Python code (assign output to `result`):",
    height=160,
    placeholder="result = 2 + 2"
)

expected_output = st.text_input(
    "Expected output (Python literal):",
    placeholder="4"
)

if st.button("Run & Verify"):
    result, error, verified, ml_pred = agent.process(code_input, expected_output)

    if error:
        st.error("Execution Error")
        st.code(error)
    else:
        st.success(f"Result: {result}")

    if verified is not None:
        if verified:
            st.success("✅ Output is CORRECT")
        else:
            st.warning("❌ Output is INCORRECT")

    if ml_pred is not None:
        st.info(
            f"ML Prediction: "
            f"{'Likely CORRECT' if ml_pred else 'Likely INCORRECT'}"
        )
        if agent.ml.accuracy:
            st.caption(f"Model accuracy: {agent.ml.accuracy:.2f}")
    else:
        st.warning("ML model not trained yet (need more data).")

st.divider()

if st.checkbox("Show execution history"):
    for idx, h in enumerate(agent.executor.history):
        st.markdown(f"### Execution {idx + 1}")
        st.code(h["code"])
        st.write("Result:", h["result"])
        if h["error"]:
            st.error("Error:")
            st.code(h["error"])
        else:
            st.success("Executed successfully")

st.divider()

if st.checkbox("Show dataset size"):
    st.write("Total samples collected:", len(agent.dataset.samples))
