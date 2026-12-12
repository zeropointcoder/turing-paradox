# Token Forge UK

A library that learns UK-English tokenisation and vector embeddings from a fully local text corpus.


## Overview
- A **UK-specific corpus** is generated internally using British spellings and vocabulary.

- Tokenisation is **frequency-based word indexing**:
    - `Vocabulary = { w | count(w) ≥ min_freq }`

- Each token is mapped to an embedding vector:
    - Initialised as `𝒩(0, 0.01)`

- Training uses a **context window update rule**:
    - For target `t` and context `c`:
        - `eₜ ← eₜ − η(eₜ − e𝑐)`
        - `e𝑐 ← e𝑐 + η(eₜ − e𝑐)`

- Semantic similarity is computed via **cosine similarity**:
    - `sim(a, b) = (a · b) / (||a|| ||b||)` 


## Run
```bash
pip install -r requirements.txt
```

```bash
### Train model
python3 token_forge_uk.py --train

### Query nearest semantic neighbours
python3 token_forge_uk.py --query colour
python3 token_forge_uk.py --query theatre
```