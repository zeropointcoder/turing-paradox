# Research Paper Summariser

AI-powered research paper summariser using TF-IDF and cosine similarity.


## Overview
- Upload a research paper in `.txt` format.

- Preprocess the text: clean, split into sentences, remove punctuation.

- Convert sentences into `TF-IDF` vectors.

- Score sentences by `cosine` similarity with the full document to select top-`N` sentences.

- Display summary and citations in the interface.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```