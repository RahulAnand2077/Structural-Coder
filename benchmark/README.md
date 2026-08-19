# `benchmark/`

| File | Role |
|---|---|
| `evaluate.py` | Main harness: three systems, one grader, retrieval + generation metrics, significance testing |
| `metrics.py` | Recall@k, MRR, nDCG@k, compilation/execution success, bootstrap and Wilcoxon |
| `make_tables.py` | Renders the manuscript's LaTeX tables and macros from a run |
| `sweep_url_weight.py` | Ablation over the weight given to documentation-URL matches |
| `run_comparison.py` | Older two-system comparison, retained for reference |
| `interactive_comparison.py` | Type a query, see both answers side by side |
| `queries/queries_50.json` | 50 PyTorch 2.x prompts |
| `queries/ground_truth.json` | Expected API symbols per query, scoped core / external / no_single_api |

## Running

```bash
python benchmark/evaluate.py --no-llm                  # retrieval only, no Ollama
python benchmark/evaluate.py --samples 3               # full run
python benchmark/evaluate.py --samples 3 --allow-exec  # adds execution accuracy
```

`--allow-exec` executes model-generated code in a subprocess. It is opt-in for
that reason.

## Recorded results — 50 queries, `llama3.1:8b`, one sample per query

Retrieval, over the 45 core-scope queries:

| Metric | lexical_rag | graph_rag |
|---|---:|---:|
| Recall@5 | 0.078 | **0.278** |
| Recall@20 | 0.100 | **0.385** |
| MRR | 0.106 | **0.264** |
| nDCG@10 | 0.268 | **0.421** |

Significant under both a paired bootstrap and a Wilcoxon signed-rank test.

Generation, over all 50:

| Metric | standalone | lexical_rag | graph_rag |
|---|---:|---:|---:|
| Grounding | 0.261 | 0.256 | **0.313** |
| Validity | 0.888 | 0.908 | 0.908 |
| Compilation | 0.640 | 0.680 | **0.740** |
| Execution | 0.180 | **0.260** | 0.240 |
| S_gen | 0.575 | 0.582 | **0.611** |

Graph-RAG beats the ungrounded baseline on `S_gen` (p=0.017 bootstrap, p=0.030
signed-rank). Against lexical retrieval the downstream difference is not
reliable (p=0.039 bootstrap but p=0.153 signed-rank), and lexical achieves the
highest execution success. The structural signal is demonstrated to improve
retrieval, not generation.

Scores move between runs — the LLM is sampled and C5 outcomes depend on the local
toolchain. `benchmark/outputs/` is regenerated per run and is not committed.
