# AI Search Assistant

A local AI assistant that retrieves the most relevant answers from a knowledge corpus.


## Overview
- **Corpus Creation:** Offline dataset of text snippets stored in a `Corpus` class.

- **Vectorisation:** 
    - Convert `text` to `numeric` form using `TF-IDF`:
        $$
        \text{TF-IDF}_{t,d} = \text{TF}_{t,d} \times \log \frac{N}{\text{DF}_t}
        $$
    - `TF = Term Frequency`, `DF = Document Frequency`

- **Similarity Computation:** 
    - `Cosine` similarity between query vector and corpus vectors:
        $$
        \text{similarity} = \frac{\vec{q} \cdot \vec{d}}{\|\vec{q}\|\|\vec{d}\|}
        $$

- **Retrieval:** Select the corpus text with the highest similarity score.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```