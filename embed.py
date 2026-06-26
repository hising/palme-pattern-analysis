"""
Embed each entry from avsnitt.csv using a multilingual sentence model
and save the result as a parquet file for clustering.
"""

import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE = "avsnitt.csv"
OUTPUT_FILE = "embeddings.parquet"
MODEL_NAME = "intfloat/multilingual-e5-base"


if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)

    # Combine code + title + description into one string for embedding
    texts = (
        "passage: " + df["code"].fillna("") + " " + df["title"].fillna("") + " " + df["description"].fillna("")
    ).tolist()

    print(f"Loading model '{MODEL_NAME}' ...")
    model = SentenceTransformer(MODEL_NAME)

    print(f"Embedding {len(texts)} entries ...")
    embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

    df_out = df.copy()
    for i, col in enumerate(range(embeddings.shape[1])):
        df_out[f"emb_{i}"] = embeddings[:, i]

    df_out.to_parquet(OUTPUT_FILE, index=False)
    print(f"Saved embeddings to {OUTPUT_FILE}")
