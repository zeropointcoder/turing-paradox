# Audio Lip Sync

A machine-learning system that learns to predict lip openness from speech audio and visualises it as ASCII lipsync.


## Overview
- Load a `WAV` audio file and convert it to `mono`

- Split the signal into short time `frames`

- Extract `frequency`-domain features from each frame

- Generate smooth `lip-openness` targets from audio energy

- Train a `regression` model

- Predict lip `openness` for each audio frame

- Visualise the predictions as an `ASCII` mouth sequence


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 generate_sample.py  # generates sample.wav for next command

python3 audio_lip_sync.py --audio sample.wav
### OUTPUT: [========= ]
  ### The brackets are the “mouth”
  ### `=` characters represent predicted mouth openness
  ### Spaces represent closed mouth
  ### ========= ≈ medium openness (about 45%)
```