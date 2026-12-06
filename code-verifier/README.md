# LLM Code Execution & Verification Agent (Code Verifier)

An interactive Python code execution agent that verifies output correctness and predicts correctness using ML.


## Overview
- User Input: Enter `Python` code (`assign` output to `result`) and optional expected output.

- Execution: Code is run safely using a `Python` executor.

- Verification: If expected output is provided, the agent checks whether the result matches it.

- ML Prediction: A `Naive Bayes model` predicts whether the code is likely correct based on previously collected code + correctness labels.

- History & Dataset: Every run is saved to execution history and dataset; the ML model retrains periodically.

- Streamlit UI: Displays result, verification, ML prediction, execution history, and dataset size.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```