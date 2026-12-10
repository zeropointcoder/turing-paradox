# Command-line Speech Translator

A command-line speech translator that records your voice, converts it to text, translates it to Spanish, and speaks the translation aloud.


## Overview
- Records `audio` from the `microphone` for a few seconds.

- Converts the recorded speech to text using `Vosk`.

- Translates the recognised text using an English-Spanish `dictionary`.

- `Speaks` the translated text aloud using `text-to-speech`.

- Retries a few times if no speech is detected.

- If the recognised text is `not` in the dictionary, outputs `traduction indisponible`.


## Run
```bash
### Download a Vosk English model (e.g., `vosk-model-small-en-us-0.15`) and extract it into `models/vosk-en`.

pip install -r requirements.txt
```

```bash
python3 speech_translator_cli.py
```