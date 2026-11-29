# Voice Assistant

A UK-English voice companion that uses an ML model to understand user commands and respond intelligently.


## Overview
- User types a command

- ML classifier predicts the intent of the command (e.g., `greeting`, `time` query, `name` query, `unknown`)

- `VoiceAssistant` speaks the predicted response in `UK` English


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### Q: What's time now?
```