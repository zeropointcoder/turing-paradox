# Multimodal Chatbot (Cognitive Assistant)

A multimodal cognitive assistant that uses ML models to respond intelligently to text and classify images.


## Overview
- Uses a `Naive Bayes classifier` trained on sample text data for sentiment analysis.

- Uses a `k`-Nearest Neighbours `(kNN)` classifier on basic handcrafted image features (`mean`, `standard deviation`, `edge count`) to classify images as `bright` or `dark`.

- Multimodal Interaction: Combines text and image predictions into one chatbot response.

- User-friendly interface for text and image input, displaying predictions instantly.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### Text input - enter text from dataset
### Text output - `positive` or `negative`
### Image input - upload image (light or dark background)
### Image output - `bright` or `dark`
### Both input - enter both and submit
### Both output - `positive` or `negative` AND `bright` or `dark`
```