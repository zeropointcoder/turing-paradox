import numpy as np
import argparse
import pickle
import os
from sklearn.cluster import KMeans


class VectorDatabase:
    def __init__(self, dim=None, index_file="vector_index.pkl"):
        # vector_index.pkl file is auto-generated
        self.dim = dim
        self.index_file = index_file
        self.vectors = []
        self.ids = []
        self.clusters = None
        self.kmeans = None

        if os.path.exists(index_file):
            self.load_index()
            if self.vectors and self.dim is None:
                self.dim = len(self.vectors[0])

    def add(self, vector, vector_id):
        vector = np.array(vector, dtype=np.float32)
        if self.dim is None:
            self.dim = vector.shape[0]
        if vector.shape[0] != self.dim:
            raise ValueError(f"\nVector dimension must be {self.dim}, got {vector.shape[0]}")
        if vector_id in self.ids:
            idx = self.ids.index(vector_id)
            self.vectors[idx] = vector
        else:
            self.vectors.append(vector)
            self.ids.append(vector_id)
        self.clusters = None  # reset clusters when adding

    def search(self, query_vector, top_k=5):
        query_vector = np.array(query_vector, dtype=np.float32)
        if query_vector.shape[0] != self.dim:
            raise ValueError(f"\nQuery vector dimension must be {self.dim}, got {query_vector.shape[0]}")
        if not self.vectors:
            return []
        vectors = np.stack(self.vectors)
        distances = np.linalg.norm(vectors - query_vector, axis=1)
        idx = np.argsort(distances)[:top_k]
        return [(self.ids[i], distances[i]) for i in idx]

    def cluster(self, n_clusters=3):
        if not self.vectors:
            print("\nNo vectors to cluster.")
            return
        vectors = np.stack(self.vectors)

        if n_clusters > len(vectors):
            raise ValueError("Number of clusters cannot exceed number of vectors.")
        
        self.kmeans = KMeans(
            n_clusters=n_clusters, 
            random_state=42, 
            n_init=10
        )
        
        self.kmeans.fit(vectors)
        self.clusters = self.kmeans.labels_

    def get_cluster_members(self, cluster_id):
        if self.clusters is None:
            print("\nClustering not performed yet.")
            return []
        return [self.ids[i] for i, c in enumerate(self.clusters) if c == cluster_id]

    def save_index(self):
        with open(self.index_file, "wb") as f:
            pickle.dump({
                "vectors": self.vectors,
                "ids": self.ids,
                "clusters": self.clusters,
                "kmeans": self.kmeans
            }, f)

    def load_index(self):
        with open(self.index_file, "rb") as f:
            data = pickle.load(f)
        vectors, ids, clusters, kmeans = data.get("vectors"), data.get("ids"), data.get("clusters"), data.get("kmeans")
        seen = {}
        for vid, vec in zip(ids, vectors):
            seen[vid] = vec
        self.ids = list(seen.keys())
        self.vectors = list(seen.values())
        self.clusters = clusters
        self.kmeans = None


class CLI:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description="Vector Database with ML Clustering CLI")
        self.parser.add_argument("--dim", type=int, default=None, help="Optional vector dimension")
        self.parser.add_argument("--add", nargs="+", help="Add vector with ID (ID followed by values)")
        self.parser.add_argument("--search", nargs="+", help="Search top-k vectors (values optionally followed by top_k)")
        self.parser.add_argument("--cluster", type=int, nargs="?", const=3, help="Perform KMeans clustering (optional n_clusters)")
        self.parser.add_argument("--members", type=int, help="List vector IDs in given cluster")
        self.args = self.parser.parse_args()
        self.db = VectorDatabase(self.args.dim)

    def run(self):
        if self.args.add:
            vector_id = self.args.add[0]
            vector = list(map(float, self.args.add[1:]))
            self.db.add(vector, vector_id)
            self.db.save_index()
            print(f"\nAdded vector with ID: {vector_id}\n")

        elif self.args.search:
            values = list(map(float, self.args.search))
            vector = values[:self.db.dim] if self.db.dim else values
            k = int(values[self.db.dim]) if self.db.dim and len(values) > self.db.dim else 5
            results = self.db.search(vector, top_k=k)
            print("\nTop results:")
            for vid, dist in results:
                print(f"{vid}: {dist:.4f}")
            print("\n")

        elif self.args.cluster is not None:
            self.db.cluster(n_clusters=self.args.cluster)
            self.db.save_index()
            print(f"\nPerformed KMeans clustering with {self.args.cluster} clusters.\n")

        elif self.args.members is not None:
            members = self.db.get_cluster_members(self.args.members)
            print(f"\nCluster {self.args.members} members: {members}\n")

        else:
            self.parser.print_help()


if __name__ == "__main__":
    CLI().run()
