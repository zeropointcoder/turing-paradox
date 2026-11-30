# Code Debugger

Predicts potential coding issues in Python scripts using a machine learning model.


## Overview
- User pastes `Python` code into the Streamlit interface.

- Static analysis checks for syntax errors and unused imports.

- ML model `compares` each line to patterns from Python’s `standard library` and flags unusual lines.

- Combined results from static checks and ML predictions are displayed as Debugger Output.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```