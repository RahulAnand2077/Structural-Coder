# `src/`

Three modules.

### `graph_rag/` — retrieval
`gnn_encoder.py` (HGT encoder, hashed features, embedding loaders) and
`retriever.py` (`GraphRAGRetriever`: lexical anchors → topological expansion →
single-hop traversal → composite re-rank). See [graph_rag/README.md](graph_rag/README.md).

### `integration_pipeline/` — loading and validation
`graph_loader.py` (`CsvGraph`), `retriever.py` (the keyword-only baseline),
`validator.py` (five checks C0–C3 and C5, plus targeted repair), `pipeline.py`
(`CombinedPipeline`, the self-healing loop). See
[integration_pipeline/README.md](integration_pipeline/README.md).

### `research_pipeline/` — orchestration
`pipeline.py` (`CsvFirstResearchPipeline`), the five-step workflow and the
GNN-versus-lexical ablation. See [research_pipeline/README.md](research_pipeline/README.md).

---

The retriever and the validator are independent: the validator consumes code
strings and knows nothing about retrieval, and the retriever consumes the
embedding cache and knows nothing about generation. Changing embedding
dimensions or the training procedure does not affect validation.
