# Multimodal Tuning

Fine-tuning a contrastive vision–language model using fully synthetic image–text pairs.


## Overview
- Generates paired images and captions entirely offline

- Encodes images with a shallow `CNN` 

- Encodes text using averaged token embeddings  

- Projects both modalities into a shared embedding space  

- Optimises contrastive alignment using symmetric cross-entropy  

**Similarity objective:**
    `sim(I, T) = (f_I(I) · f_T(T)) / (||f_I(I)|| ||f_T(T)||)`

**Contrastive loss:**
    `L = 1/2 ( CE(S, y) + CE(Sᵀ, y) )`


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 multimodal_tuning.py
```