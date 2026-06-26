"""
Cluster embeddings with UMAP + HDBSCAN and print a summary of each cluster.
"""

import hdbscan
import numpy as np
import pandas as pd
import umap

INPUT_FILE = "embeddings.parquet"


def load_embeddings(path: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(path)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    return df, df[emb_cols].values


def reduce(embeddings: np.ndarray, n_components: int = 10) -> np.ndarray:
    print("Reducing dimensions with UMAP ...")
    reducer = umap.UMAP(n_components=n_components, metric="cosine", random_state=42)
    return reducer.fit_transform(embeddings)


def cluster(reduced: np.ndarray, min_cluster_size: int = 3) -> np.ndarray:
    print("Clustering with HDBSCAN ...")
    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    return clusterer.fit_predict(reduced)


if __name__ == "__main__":
    df, embeddings = load_embeddings(INPUT_FILE)
    reduced = reduce(embeddings)
    labels = cluster(reduced)

    df["cluster"] = labels
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    print(f"\nFound {n_clusters} clusters, {n_noise} unclustered entries.\n")

    for cluster_id in sorted(set(labels)):
        members = df[df["cluster"] == cluster_id]
        label = "Unclustered" if cluster_id == -1 else f"Cluster {cluster_id}"
        codes = ", ".join(members["code"].dropna().head(8).tolist())
        print(f"{label} ({len(members)} entries): {codes}")

    df.to_parquet("clustered.parquet", index=False)
    print("\nSaved results to clustered.parquet")
