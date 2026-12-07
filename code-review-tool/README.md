# Code Review Tool

ML-powered Python code reviewer that predicts code quality and suggests improvements.


## Overview
- Extract code features (`functions`, `classes`, `comment` lines, `token` counts).

- Train an ML classifier `(Random Forest)` on synthetic labelled data.

- Given new `Python` code, predict code quality (`Good` / `Needs Improvement`).

- Provide human-readable suggestions based on features and prediction.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```