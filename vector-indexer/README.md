# Vector Indexer

Vector embedding database with unsupervised clustering for ML-driven similarity search.


## Overview
- Generate feature vectors from numeric datasets.

- Store vectors in a persistent database.

- Perform unsupervised `ML` using `KMeans` clustering to group similar vectors.

- Provide `top-k` nearest vectors both via `distance` and `cluster membership`.


## Run
```bash
pip install -r requirements.txt
```

```bash
# Add vectors
python3 vector_indexer.py --add v1 0.1 0.2 0.3
python3 vector_indexer.py --add v2 0.4 0.5 0.6
python3 vector_indexer.py --add v3 0.7 0.8 0.9

# Search nearest to [0.5,0.5,0.5]
python3 vector_indexer.py --search 0.5 0.5 0.5

# Cluster into 2 groups
python3 vector_indexer.py --cluster 2

# List members in cluster 1
python3 vector_indexer.py --members 1

```