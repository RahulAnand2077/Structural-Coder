# `src/research_pipeline/`

`CsvFirstResearchPipeline` orchestrates the workflow.

| Step | What it does |
|---|---|
| 1 | Load `nodes.csv` and `edges.csv` |
| 2 | Report graph structure (counts, relation histogram) |
| 3 | Load the embedding cache, or train if it is absent |
| 4 | Retrieve, prompt Ollama, return the answer |
| 5 | Ablation: GNN retrieval versus lexical retrieval |

Step 3 loads `outputs/gnn_embeddings.jsonl` in about two seconds and reports
`status: loaded_from_cache`. It also patches unqualified CSV names with the
fully-qualified `display_name` from the cache, enriching 1,802 nodes.

## Scoring

```
retrieval  query keywords covered by the retrieved node text
grounding  fraction of query-relevant API_* symbols appearing in the answer
validity   passed checks / total, over C0-C3 and C5 (a skip counts 0.5)

final    = 0.4 * retrieval + 0.6 * (0.5 * grounding + 0.5 * validity)
final_gen =                         0.5 * grounding + 0.5 * validity
```

`final_gen` is the like-for-like comparison. A system with no retriever scores
`retrieval = 0` by construction, so `final` is not comparable across systems that
differ in whether they retrieve at all.

For the full evaluation — three systems, standard retrieval metrics, execution
accuracy and significance testing — use `benchmark/evaluate.py` rather than
`step5_ablation_study`.
