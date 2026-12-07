# Video Captioning Model

Video captioning using a deterministic CNN-RNN pipeline to demonstrate an end-to-end ML workflow.


## Overview
- User uploads a video through the interface.

- `VideoFrameExtractor` extracts a `fixed` number of frames from the video.

- `FrameFeatureExtractor` (CNN) converts frames into feature vectors.

- `CaptionGenerator` (a GRU + linear layer) generates a sequence of `word indices` from features.

- Deterministic seeding ensures the same video produces the same caption after initial runs.

- Streamlit displays the video and the generated caption.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py

### Repeated words in captions
### Untrained RNN outputs arbitrary indices repeatedly
### The model hasn’t learned any mapping from video → language
### Even if the same video is uploaded multiple times, the network has no way to know what a man, dog, or running looks like — it just produces output based on random feature vectors.
```