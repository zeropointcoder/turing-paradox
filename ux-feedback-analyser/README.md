# UX Feedback Analyser

Analyses UX feedback to predict sentiment and highlight positive or negative words for actionable insights


## Overview
- **Offline dataset:** UX feedback phrases labelled positive or negative.

- **Text processing:** Converts text to features using `Bag of Words` + `TF-IDF`.

- **Classification:** `Multinomial Naive Bayes` predicts overall sentiment.

- **Word-level insights:** Highlights words as `positive/negative` if they strongly influence sentiment.

- **User interaction:** `Analyse` button triggers prediction and highlights in Streamlit.

- **Evaluation:** Stratified train/test split with classification report to check model performance.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```