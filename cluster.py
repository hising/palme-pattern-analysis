"""
Two-level clustering of embeddings:
  Level 1 — UMAP + HDBSCAN over all entries
  Level 2 — re-cluster any top-level cluster exceeding SPLIT_THRESHOLD entries
"""

import hdbscan
import numpy as np
import pandas as pd
import umap

INPUT_FILE = "embeddings.parquet"
OUTPUT_FILE = "clustered.parquet"

SPLIT_THRESHOLD = 50  # re-cluster top-level clusters larger than this


def load_embeddings(path: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(path)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    return df, df[emb_cols].values


def reduce(embeddings: np.ndarray, n_components: int = 10) -> np.ndarray:
    reducer = umap.UMAP(n_components=n_components, metric="cosine", random_state=42)
    return reducer.fit_transform(embeddings)


def run_hdbscan(reduced: np.ndarray, min_cluster_size: int, min_samples: int = 1) -> np.ndarray:
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    return clusterer.fit_predict(reduced)


def print_cluster(label: str, members: pd.DataFrame) -> None:
    print(f"\n  === {label} ({len(members)} entries) ===")
    for _, row in members.sort_values("code").iterrows():
        title = row["title"] if pd.notna(row["title"]) and row["title"] else "—"
        print(f"    {row['code']:<10} {title}")


if __name__ == "__main__":
    df, embeddings = load_embeddings(INPUT_FILE)

    print("Level 1: reducing dimensions ...")
    reduced = reduce(embeddings)

    print("Level 1: clustering ...")
    df["cluster"] = run_hdbscan(reduced, min_cluster_size=3)
    df["subcluster"] = -1

    top_clusters = sorted(df["cluster"].unique())
    n_top = len([c for c in top_clusters if c != -1])
    print(f"Found {n_top} top-level clusters.\n")

    for cid in top_clusters:
        members = df[df["cluster"] == cid]
        top_label = "Unclustered" if cid == -1 else f"Cluster {cid}"

        if cid != -1 and len(members) > SPLIT_THRESHOLD:
            print(f"{top_label} ({len(members)} entries) — too large, splitting ...")
            sub_embeddings = embeddings[members.index]
            sub_reduced = reduce(sub_embeddings)
            sub_labels = run_hdbscan(sub_reduced, min_cluster_size=3, min_samples=2)
            df.loc[members.index, "subcluster"] = sub_labels

            n_sub = len(set(sub_labels)) - (1 if -1 in sub_labels else 0)
            n_noise = (sub_labels == -1).sum()
            print(f"  → {n_sub} sub-clusters, {n_noise} unclustered\n")

            for sub_id in sorted(set(sub_labels)):
                sub_members = df[(df["cluster"] == cid) & (df["subcluster"] == sub_id)]
                sub_label = f"{top_label} / Unclustered" if sub_id == -1 else f"{top_label} / Sub {sub_id}"
                print_cluster(sub_label, sub_members)
        else:
            print_cluster(top_label, members)

    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")
