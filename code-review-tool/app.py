import streamlit as st
import ast
import tokenize
import io
import random
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# Model Classes
class CodeAnalyser:
    def __init__(self, code: str):
        self.code = code
        self.tree = None

    def parse_code(self):
        try:
            self.tree = ast.parse(self.code)
            return True, "Code parsed successfully"
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"

    def count_functions(self):
        if not self.tree:
            return 0
        return sum(isinstance(node, ast.FunctionDef) for node in ast.walk(self.tree))

    def count_classes(self):
        if not self.tree:
            return 0
        return sum(isinstance(node, ast.ClassDef) for node in ast.walk(self.tree))

    def check_comments(self):
        f = io.StringIO(self.code)
        tokens = list(tokenize.generate_tokens(f.readline))
        comment_lines = [tok.start[0] for tok in tokens if tok.type == tokenize.COMMENT]
        return len(comment_lines)

    def code_length(self):
        return len(self.code.splitlines())

    def feature_vector(self):
        return [
            self.count_functions(),
            self.count_classes(),
            self.check_comments(),
            self.code_length()
        ]


class CodeMLModel:
    def __init__(self):
        self.model = RandomForestClassifier()
        self.trained = False

    def generate_synthetic_data(self, n_samples=200):
        X = []
        y = []
        for _ in range(n_samples):
            funcs = random.randint(0, 5)
            classes = random.randint(0, 3)
            comments = random.randint(0, 10)
            length = random.randint(5, 200)
            quality = 1 if funcs + classes + comments > 5 else 0  # 1 = Good, 0 = Needs Improvement
            X.append([funcs, classes, comments, length])
            y.append(quality)
        return X, y

    def train(self):
        X, y = self.generate_synthetic_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        self.model.fit(X_train, y_train)
        self.trained = True
        y_pred = self.model.predict(X_test)
        print(f"ML Model Accuracy on synthetic data: {accuracy_score(y_test, y_pred):.2f}")

    def predict(self, features):
        if not self.trained:
            self.train()
        return self.model.predict([features])[0]


class CodeReviewer:
    def __init__(self, analyser: CodeAnalyser, ml_model: CodeMLModel):
        self.analyser = analyser
        self.ml_model = ml_model

    def review(self):
        success, msg = self.analyser.parse_code()
        if not success:
            return {"Status": "Error", "Message": msg}

        features = self.analyser.feature_vector()
        quality = self.ml_model.predict(features)

        suggestions = []
        if self.analyser.count_functions() < 1:
            suggestions.append("Consider adding at least one function.")
        if self.analyser.count_classes() < 1:
            suggestions.append("Consider adding classes to structure your code.")
        if self.analyser.check_comments() < 1:
            suggestions.append("Add comments to improve readability.")

        if quality == 1:
            suggestions.append("ML Prediction: Code quality is good.")
        else:
            suggestions.append("ML Prediction: Code quality needs improvement.")

        return {
            "Status": "Success",
            "Suggestions": suggestions,
            "Functions": features[0],
            "Classes": features[1],
            "Comments": features[2],
            "Lines": features[3],
            "ML_Prediction": "Good" if quality == 1 else "Needs Improvement"
        }


# Streamlit UI
st.set_page_config(page_title="ML Code Inspector", layout="wide")
st.title("ML Code Inspector: Python Code Quality Predictor")

code_input = st.text_area("Paste your Python code here:", height=300)

if st.button("Review Code"):
    if code_input.strip() == "":
        st.warning("Please enter some Python code to review.")
    else:
        analyser = CodeAnalyser(code_input)
        ml_model = CodeMLModel()
        reviewer = CodeReviewer(analyser, ml_model)
        results = reviewer.review()

        if results["Status"] == "Error":
            st.error(results["Message"])
        else:
            st.subheader("Code Metrics")
            st.write(f"Functions: {results['Functions']}")
            st.write(f"Classes: {results['Classes']}")
            st.write(f"Comment Lines: {results['Comments']}")
            st.write(f"Total Lines: {results['Lines']}")
            st.write(f"ML Prediction: {results['ML_Prediction']}")

            st.subheader("Suggestions")
            for sug in results["Suggestions"]:
                st.markdown(f"- {sug}")
