# AI Portfolio FAQ Bot

An ML-powered FAQ bot for AI/ML portfolios using TF-IDF and cosine similarity.


## Overview
- Preprocess questions in the `FAQ` dataset.

- Convert questions into `TF-IDF` vectors.

- Convert user query into `TF-IDF` vector.

- Compute `cosine similarity` between query and all FAQ questions.

- Return the answer with the highest `similarity` if it passes a threshold.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```