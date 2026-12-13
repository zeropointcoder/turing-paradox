# LLM Dashboard

Local LLM that uses ML to classify queries and provide context-aware responses.


## Overview
- Build a small dataset of prompts and intents in code.
- Vectorise text using `TF-IDF`.
- Train a `Logistic Regression classifier` on the dataset.
- When user inputs a query, classify its intent.
- Return a pre-defined response corresponding to the predicted intent.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```