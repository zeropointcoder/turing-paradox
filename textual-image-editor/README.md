# Textual Image Editor (Text-Driven Image Editing)

A text-driven image editor that uses a machine learning model to automatically apply brightness, blur, sharpen, warm, and cool edits.


## Overview
- Instruction-to-Vector Encoding: Convert text instruction into a simple one-hot vector of edits.

- Synthetic Dataset: Generate pairs of original and edited images for training.

- CNN Regression Model: A convolutional network predicts the edited image from the original image + instruction vector.

- Training: Model learns to apply edits.

- Inference: User uploads an image and types instructions → ML model predicts edited image.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### Visible difference in original and edited image may be subtle
```