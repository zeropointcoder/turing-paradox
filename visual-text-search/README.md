# Visual Text Search

A multimodal retrieval system that matches text queries to images using shared feature representations.


## Overview
- Synthetic images are generated using `geometric` primitives

- Each `image` is `encoded` using a normalised colour histogram

- Text captions are embedded using `TF-IDF`

- Image and text vectors are concatenated into a joint space

- Retrieval uses `cosine` similarity:
    $$
    \text{similarity}(q, x) = \frac{q \cdot x}{\|q\| \|x\|}
    $$


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```