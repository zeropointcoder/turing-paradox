# Adaptive Learning Tutor

Predicts a student’s likelihood of passing exercises and recommends personalised exercises accordingly.


## Overview
- Creates synthetic student-exercise interactions using study `hours`, `prior` knowledge, `topic`, and `difficulty`.

- Train Model: Fits a `Random Forest classifier` to predict the probability of passing each exercise.

- Make Recommendations: For given user inputs (`hours` studied, `prior` knowledge, `selected` topics), ranks exercises from hardest to easiest based on predicted success probability.

- Interactive Interface: Streamlit app displays personalised exercise recommendations with difficulty labels and pass probabilities.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```