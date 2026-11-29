import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ML Classes
class InvoiceDataGenerator:
    def __init__(self, num_samples=500):
        self.num_samples = num_samples

    def generate(self):
        np.random.seed(42)
        data = []

        for _ in range(self.num_samples):
            num_items = np.random.randint(1, 10)
            items = np.random.uniform(5, 500, size=num_items)
            subtotal = sum(items)
            vat = subtotal * 0.2
            total_correct = subtotal + vat

            # Introduce errors in 20% of invoices
            if np.random.rand() < 0.2:
                total = total_correct * (1 + np.random.uniform(-0.1, 0.1))  # ±10% error
                error_flag = 1
            else:
                total = total_correct
                error_flag = 0

            total_diff = total - total_correct
            data.append([subtotal, vat, total, total_diff, error_flag])

        columns = ['subtotal', 'vat', 'total', 'total_diff', 'error']
        return pd.DataFrame(data, columns=columns)


class InvoiceModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def evaluate(self, X, y):
        preds = self.predict(X)
        return accuracy_score(y, preds)


# Streamlit UI
st.set_page_config(page_title="Invoice Error Predictor", layout="wide")
st.title("Invoice Error Predictor")

st.markdown("""
Predict whether an invoice contains errors using a machine learning model trained on synthetic invoice data.
""")

# Generate offline dataset
generator = InvoiceDataGenerator(num_samples=500)
df = generator.generate()

# Prepare features and target
X = df[['subtotal', 'vat', 'total', 'total_diff']]
y = df['error']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model offline
model = InvoiceModel()
model.train(X_train, y_train)
accuracy = model.evaluate(X_test, y_test)
st.markdown(f"**Model accuracy on test set:** {accuracy*100:.2f}%")

# User input
num_items = st.number_input("Number of line items:", min_value=1, max_value=10, value=3, step=1)
items = []
for i in range(int(num_items)):
    val = st.number_input(f"Line item {i+1} (£):", min_value=0.0, step=0.01, format="%.2f")
    items.append(val)

subtotal = sum(items)
vat = subtotal * 0.2
total = st.number_input("Invoice total (£):", min_value=0.0, step=0.01, format="%.2f")

total_diff = total - (subtotal + vat)
input_df = pd.DataFrame([[subtotal, vat, total, total_diff]], columns=X.columns)

if st.button("Predict Error"):
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if pred == 1:
        st.error(f"❌ This invoice is likely incorrect (Probability: {proba*100:.1f}%)")
    else:
        st.success(f"✅ This invoice appears correct (Probability: {(1-proba)*100:.1f}%)")
