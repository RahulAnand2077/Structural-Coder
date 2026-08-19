# `src/graph_rag/` — retrieval engine

| File | Role |
|---|---|
| `gnn_encoder.py` | `HeteroGraphEncoder` (HGTConv), `LowRankBilinearDecoder`, hashed text features, embedding loaders |
| `retriever.py` | `GraphRAGRetriever` — anchors → topological expansion → re-rank |

## Two encoders, two dimensions

The committed embeddings come from [`notebooks/gnn_encoder_improved.ipynb`](../../notebooks/gnn_encoder_improved.ipynb):
1024-D input features → **3** HGTConv layers, 4 heads, hidden 256 → **256-D**
output, trained for 87 epochs (configured 400, early-stopped).

`gnn_encoder.py` is a lighter in-repo port — **2** layers, **96-D** by default —
that runs only when no cache file exists. If you see the two dimensions disagree,
this is why.

## Retrieval

The embeddings encode **graph position, not language**, so a query cannot be
embedded and compared directly. There is no text encoder in this system.
Retrieval instead enters the graph lexically:

1. **Lexical anchor discovery** — brute-force token overlap over all 24,485 nodes,
   scoring `label + name + url`, keeping `seed_k` anchors (default 4).
2. **Topological expansion** — mean anchor vector, cosine over the 256-D
   embeddings, top 20. This reaches APIs sharing *edges* with the anchors but no
   keywords with the query.
3. **1-hop graph expansion** — walk `adj` and `rev_adj` from the anchors.
4. **Composite re-rank** — `1.0·gnn + 2.0·lexical + 0.05·min(20, degree)`, plus
   +1.0 for callable APIs, +0.3 for `PyTorchConcept`, +0.5 for a non-empty name,
   −0.5 for bare documentation endpoints.

Only the top **5** ranked nodes reach the prompt.

> Because `_searchable_text` includes the node URL, a documentation page whose URL
> contains two query tokens earns +4.0 from the lexical term — more than the +1.0
> callable-API bonus. Doc pages consequently occupy a majority of prompt slots on
> many queries. Measure it with `python benchmark/evaluate.py --no-llm`.

## Embedding cache

`outputs/gnn_embeddings.jsonl` (24,485 × 256-D plus `display_name`) is the
default and the only file inference needs. `outputs/gnn_embeddings.pt` loads
faster but carries no display names, so fully-qualified symbol enrichment is lost.
