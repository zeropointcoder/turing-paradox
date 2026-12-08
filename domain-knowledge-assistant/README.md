# Domain-specific Knowledge Assistant

An ML-powered knowledge assistant that classifies user queries and returns the most relevant predefined technical explanation.


## Overview
- Predefined knowledge entries are treated as `labelled` documents.

- `TF-IDF` vectoriser converts text queries into numerical features.

- A `Naive Bayes classifier` is trained on these entries.

- User query is classified, and the predicted topic’s explanation is returned.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```