# Invoice Total Checker / Predictor

Predicts whether an invoice contains errors using a machine learning model trained on synthetic invoice data.


## Overview
- Synthetic dataset is generated:
    - Random line items
    - Subtotal = sum(items)
    - `VAT = 20% of subtotal`
    - `Total = subtotal + VAT ± 10% error (20% of invoices)`

- Features used for `ML`:
    - subtotal
    - VAT
    - total
    - `total_diff = total - (subtotal + VAT)`

- `RandomForestClassifier` predicts if an invoice likely `contains` an error.

- Probability of `error` is shown for more insight.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### NOTE: add VAT to calculate `invoice total`
```