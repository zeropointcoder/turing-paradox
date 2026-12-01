# Medical Chatbot

A local medical chatbot that answers general health questions using semantic similarity over curated clinical knowledge.


## Overview
- A small, static `medical knowledge base` is stored locally as text.

- User input is converted into a numerical vector using `TF-IDF`.

- Each knowledge entry is also represented as a TF-IDF vector.

- Similarity is computed using `cosine similarity`:
    `similarity(A, B) = (A · B) / (||A|| × ||B||)`

- The most semantically similar medical statement from `medical knowledge base` is returned.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```