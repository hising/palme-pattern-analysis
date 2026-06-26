# palme-pattern-analysis

ML/AI pipeline for finding semantic patterns in the Palme murder investigation materials indexed at [wpu.nu](https://wpu.nu/wiki/Avsnitt).

## Pipeline

```
fetch.py → avsnitt.csv → embed.py → embeddings.parquet → cluster.py → clustered.parquet
```

1. **fetch.py** — pulls the Avsnitt index via the MediaWiki API and parses it into a structured CSV (code, title, description)
2. **embed.py** — embeds each entry using `intfloat/multilingual-e5-base` (handles Swedish)
3. **cluster.py** — reduces dimensions with UMAP and clusters with HDBSCAN to surface non-obvious groupings

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python fetch.py       # → avsnitt.csv
python embed.py       # → embeddings.parquet
python cluster.py     # → clustered.parquet + cluster summary
```

## Requirements

Runs fully locally (CPU). Tested on AMD Ryzen 5 5600X with 62 GB RAM.

## Data source

[Palme Utredningen Wiki — Avsnitt](https://wpu.nu/wiki/Avsnitt)
