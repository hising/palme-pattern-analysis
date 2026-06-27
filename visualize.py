"""
Reduce embeddings to 2D with UMAP and produce an interactive HTML scatter plot.
Each point is an Avsnitt entry, colored by cluster, with hover showing code + title.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import umap

INPUT_FILE = "clustered.parquet"
OUTPUT_FILE = "clusters.html"


def cluster_label(row: pd.Series) -> str:
    cid = int(row["cluster"])
    sub = int(row["subcluster"])
    if cid == -1:
        return "Unclustered"
    if sub != -1:
        return f"C{cid}/S{sub}"
    return f"C{cid}"


if __name__ == "__main__":
    df = pd.read_parquet(INPUT_FILE)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    embeddings = df[emb_cols].values

    print("Reducing to 2D ...")
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)
    coords = reducer.fit_transform(embeddings)

    df["x"] = coords[:, 0]
    df["y"] = coords[:, 1]
    df["label"] = df.apply(cluster_label, axis=1)
    df["title"] = df["title"].fillna("—")
    df["hover"] = df["code"] + " — " + df["title"]

    fig = px.scatter(
        df,
        x="x",
        y="y",
        color="label",
        hover_name="hover",
        hover_data={"x": False, "y": False, "label": True},
        title="Palme Investigation — Section Clusters",
        width=1200,
        height=800,
    )
    fig.update_traces(marker=dict(size=8, opacity=0.85))
    fig.update_layout(legend_title_text="Cluster", font=dict(size=13))

    fig.write_html(OUTPUT_FILE)
    print(f"Saved to {OUTPUT_FILE} — open in a browser.")
