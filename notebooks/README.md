# `notebooks/`

| Notebook | Contents |
|---|---|
| `gnn_encoder_improved.ipynb` | Trains the HGT encoder that produced the committed 256-D embeddings: 1024-D input features, 3 HGTConv layers, 4 heads, 87 epochs (configured 400, early-stopped) |
| `../creating_embed.ipynb` | Earlier exploration; encodes node text with `mxbai-embed-large-v1` into 1024-D vectors and writes them into Neo4j |

Earlier revisions of this file listed `gnn_encoder.ipynb` and `web_crawler.ipynb`.
Neither is committed.

```bash
pip install jupyter && jupyter notebook notebooks/
```

The notebooks are exploratory. Production code is in `src/`; nothing in `src/`
imports from them, and no notebook needs to run to use the system — the
embeddings they produced are committed under `outputs/`.
