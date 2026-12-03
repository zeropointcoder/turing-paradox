# Mini Language Model

A compact character-level language model generating UK English-style text.


## Overview
- Dataset: Uses a tiny built-in UK English text snippet.

- Encoding: Each character is converted to a number.

- Model: Learns probabilities of which character comes next using a simple table (matrix).

- Softmax: Turns raw numbers into probabilities.

- Training:
    - Look at each character and the one after it.
    - Compare predicted probabilities to actual next character.
    - Adjust the table slightly to improve predictions.

- Text Generation:
    - Start with a character.
    - Pick the next character based on learned probabilities.
    - Repeat to form a string of text.


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 mini_language_model.py
```