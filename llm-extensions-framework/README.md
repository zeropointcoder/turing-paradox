# LLM Extensions Framework

A plugin-based framework where each plugin is an ML model trained on automatically generated synthetic text for generalisable classification.


## Overview
- Plugins generate synthetic sentences automatically using templates and interchangeable words.

- `TF-IDF` vectorisation converts text to numerical features.

- `Naive Bayes` trains on these generated sentences.

- User input is classified by all registered plugins.


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 llm_extensions_framework.py
```