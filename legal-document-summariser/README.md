# AI Legal Document Summariser

Summarises legal documents into concise UK English sentences using TF-IDF weighted TextRank algorithm.


## Overview
- Text preprocessing: clean text, split into sentences.

- Tokenisation: lowercase and extract words.

- `TF-IDF` weighting: each sentence vector weighted by word importance.
    $$
    tfidf(w, s) = tf(w, s) \cdot idf(w)
    $$

- Sentence similarity: `cosine` similarity between `TF-IDF` vectors.
    $$
    sim(s_i, s_j) = \frac{\vec{s_i} \cdot \vec{s_j}}{\|\vec{s_i}\|\|\vec{s_j}\|}
    $$

- Rank sentences using `PageRank`-like iterative algorithm:
    $$
    score(i) = (1-d) + d \sum_j matrix[j][i] \cdot score(j)
    $$

- Return top `N` sentences as summary.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### For simple input it looks like extraction, but the code qualifies as a genuine summariser for longer or more complex documents.
```