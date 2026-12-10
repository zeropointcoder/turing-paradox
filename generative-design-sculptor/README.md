# Generative Design Sculptor

AI-based procedural design generator for conceptual architectural forms.


## Overview
- **Data Generation**: Generates synthetic architectural parameter vectors.
    `X = np.random.rand(n_samples, n_features)`
  
- **Generative Model**: PCA-based generation
    - Fit PCA: `components = PCA(n_components=k).fit(data).components_`
    - Generate new designs: `design = mean_component + random_variation`

- **Evaluation**: Simple sum of feature values for a `design score`
    `score = np.sum(design_vector)`

- **Visualisation**: Line plots of generated design feature vectors


## Run
```bash
pip install -r requirements.txt
```

```bash
python3 generative_design_sculptor.py
```