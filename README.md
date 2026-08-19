<h1 align="center">🧠 Structural-Coder</h1>

<p align="center">
  <b>Grounded PyTorch code generation from a 24K-node knowledge graph + a heterogeneous GNN.</b><br/>
  <i>Retrieve real API symbols → prompt a local LLM with them → validate the code that comes back.</i>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="PyG" src="https://img.shields.io/badge/PyTorch%20Geometric-HGTConv-3C2179">
  <img alt="Ollama" src="https://img.shields.io/badge/LLM-Ollama%20·%20llama3.1%3A8b-000000">
  <img alt="Graph" src="https://img.shields.io/badge/graph-24%2C485%20nodes%20·%2047%2C958%20edges-2E7D32">
</p>

---

## TL;DR

A plain LLM answers PyTorch questions from memory, and invents API names when memory runs out. Structural-Coder does three things instead:

1. **Retrieves** real symbols from a knowledge graph scraped out of the official PyTorch docs — using lexical anchors *plus* a heterogeneous GNN so it can reach APIs that share **edges** with your query, not just keywords.
2. **Prompts** a local Ollama model with those symbols, split into callable APIs vs. read-only concepts, under an advisory rule ("ignore these if they don't fit").
3. **Validates** the generated code with an executable check suite — parse, import resolution, CUDA guarding, GPU-path alignment, and a real `torch.compile` graph-break probe in a subprocess.

Everything runs locally. No API keys, no cloud calls.

---

## Contents

- [Quickstart](#-quickstart)
- [How it works](#-how-it-works)
- [The knowledge graph](#-the-knowledge-graph)
- [The GNN](#-the-gnn)
- [Validation (C0–C5)](#-validation-c0c5)
- [Benchmark](#-benchmark)
- [Repository map](#-repository-map)
- [Use it as a library](#-use-it-as-a-library)
- [Tests](#-tests)
- [Troubleshooting](#-troubleshooting)
- [Known gaps](#-known-gaps)
- [Authors](#-authors)

---

## 🚀 Quickstart

**Requirements:** Python 3.11+, [Ollama](https://ollama.com), and ~8 GB free RAM for `llama3.1:8b`.

```bash
# 1 — Environment
git clone <this-repo> && cd Structural-Coder
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2 — Local LLM (separate terminal, leave it running)
ollama serve
ollama pull llama3.1:8b

# 3 — Ask it something, side by side against the raw model
python benchmark/interactive_comparison.py --model llama3.1:8b

# 4 — Full batch benchmark → benchmark/outputs/
python benchmark/run_comparison.py --models llama3.1:8b
```

> **Run every command from the repository root.** Both scripts resolve their data paths relative to the project root, and the default paths (`data/`, `outputs/`, `benchmark/queries/`) assume it.

No GNN training is needed to run any of this — the pre-computed embeddings in `outputs/gnn_embeddings.jsonl` are committed, and `step3_gnn_training()` loads them from cache in a couple of seconds.

<details>
<summary><b>Useful flags</b></summary>

| Flag | Default | Notes |
|---|---|---|
| `--models` | `llama3.1:8b` | Comma-separated Ollama models to run as opponents. The **first** one also generates our system's answers, so the comparison is same-model, context vs. no-context. |
| `--queries-file` | `benchmark/queries/queries.json` | 10 queries. Swap in `benchmark/queries/queries_50.json` for the 50-query set. |
| `--top-k` | `20` | Nodes retrieved per query (the prompt is built from the top 5). |
| `--target-hardware` | `H100` | Anything starting with `h`, or containing `gpu`/`cuda`, makes check **C2** require a GPU path in the generated code. |
| `--embedding-cache` | `outputs/gnn_embeddings.jsonl` | `.jsonl`, `.pt`, and legacy `.json` are all accepted. |
| `--output-json` / `--output-report` | `benchmark/outputs/comparison{.json,_report.md}` | Written at the end of a run. |

</details>

---

## 🔬 How it works

```mermaid
flowchart TD
    Q["User query<br/>e.g. 'flash attention with fallback'"] --> T["Tokenize · drop 38 stopwords<br/>('torch', 'write', 'code', …)"]
    T --> P1
    subgraph RET["GraphRAGRetriever · src/graph_rag/retriever.py"]
      direction TB
      P1["① Lexical anchor discovery<br/>brute-force scan of all 24,485 nodes → 4 anchors"]
      P2["② Topological expansion<br/>mean anchor vector · cosine over 256-D embeddings → 20 neighbours"]
      P3["③ 1-hop graph expansion<br/>walk adj + rev_adj from the anchors"]
      P4["④ Hybrid re-rank<br/>1·GNN + 2·lexical + 0.05·degree + type bonus"]
      P1 --> P2 --> P3 --> P4
    end
    P4 --> CTX["Top-k context — default k = 20"]
    CTX --> PR["Prompt builder — top 5 only<br/>💻 callable APIs vs 📚 read-only concepts"]
    PR --> LLM["Ollama · llama3.1:8b<br/>127.0.0.1:11434"]
    LLM --> V["ActiveValidator<br/>C0 · C1 · C2 · C3 · C5"]
    V --> OUT["Grounded, validated PyTorch code"]
```

**Why the anchors are lexical.** The embeddings encode *graph position*, not English — there is no text encoder in this system. So a query can't be embedded directly; it first has to land on real nodes by name, and only then does the GNN take over. That hand-off is the whole trick: step ① gets you onto the graph, step ② finds APIs that share **edges** with those anchors while sharing zero keywords with your question.

**Why re-ranking has a type bonus.** 73% of the graph is `Concept` and another 11% is `API_Endpoint` (documentation URLs). Without a thumb on the scale, retrieval drowns in prose pages. Callable nodes (`API_Class` / `API_Function` / `API_Method`) get **+1.0**, `PyTorchConcept` **+0.3**, named nodes **+0.5**, and bare doc endpoints **−0.5**.

**Why only 5 nodes reach the prompt.** An 8B model given 20 loosely-related symbols starts importing documentation page titles. Truncating to the 5 best, labelling them as advisory, and explicitly separating concepts from APIs keeps the failure mode away.

---

## 📊 The knowledge graph

Scraped from the official PyTorch documentation, shipped as two CSVs in [`data/`](data/).

<table>
<tr><td valign="top">

**`nodes.csv` — 24,485 rows**<br/>`Id, Label, Name, URL`

| Label | Count |
|---|---:|
| `Concept` | 17,943 |
| `API_Endpoint` | 2,747 |
| `CodeSnippet` | 1,985 |
| `API_Parameter` | 1,119 |
| `API_Method` | 271 |
| `API_Function` | 264 |
| `API_Class` | 142 |
| `PyTorchConcept` | 7 |
| `DeprecatedAPI` | 7 |

</td><td valign="top">

**`edges.csv` — 47,958 rows**<br/>`Source, Target, Type`

| Type | Count |
|---|---:|
| `EXPLAINS` | 27,090 |
| `REFERENCES` | 16,710 |
| `IMPLEMENTS` | 2,343 |
| `HAS_PARAM` | 1,119 |
| `CONTAINS` | 637 |
| `CALLS` | 48 |
| `REPLACES` | 7 |
| `RELATED_TO` | 4 |

</td></tr>
</table>

### How the files connect at runtime

```mermaid
flowchart LR
    N["data/nodes.csv<br/>24,485 rows"] --> GL["graph_loader.py"]
    E["data/edges.csv<br/>47,958 rows"] --> GL
    GL --> CG["CsvGraph<br/>nodes · adj · rev_adj"]
    EMB["outputs/gnn_embeddings.jsonl<br/>24,485 × 256-D"] --> LD["load_embeddings_from_jsonl()"]
    LD -->|"embedding tensor"| R["GraphRAGRetriever"]
    LD -->|"display_name patches node.name<br/>'SymInt' → 'torch.SymInt'"| CG
    CG --> R
    R --> P["prompt → Ollama → validator"]
```

That second arrow matters more than it looks. The CSV stores bare names (`SymInt`, `Module`); the JSONL carries fully-qualified paths (`torch.SymInt`, `torch.nn.Module`). The pipeline patches the graph in memory at load time — *only* when the display name is a dotted path and isn't a URL — so the LLM sees importable symbols instead of ambiguous stubs. On the committed data this enriches **1,802 nodes**, reported as `nodes_enriched` in the step-3 report.

### What's in `outputs/`

| File | Used at inference? | Purpose |
|---|:--:|---|
| `gnn_embeddings.jsonl` | ✅ **yes, default** | 24,485 × 256-D vectors + `display_name` + `node_type`. ~134 MB. |
| `gnn_embeddings.pt` | ✅ optional | Same vectors keyed by node type — ~5× faster to load, but carries **no** display names, so name enrichment is lost. |
| `best_model.pt` | ❌ | Trained HGT weights. Produced the embeddings; not needed to use them. |
| `hetero_graph.pt` · `train_graph.pt` · `split_state.pt` | ❌ | Training-time graph objects and splits. |
| `hetero_metadata.json` | ❌ | Node/edge type schema (9 node types, 22 typed edge relations incl. reverses). |
| `training_summary.json` | ❌ | 87 epochs of history, thresholds, val/test metrics. |

---

## 🧬 The GNN

> **Two encoders live in this repo.** The committed embeddings come from [`notebooks/gnn_encoder_improved.ipynb`](notebooks/gnn_encoder_improved.ipynb) (1024-D hashed features → 3 HGTConv layers → **256-D**). [`src/graph_rag/gnn_encoder.py`](src/graph_rag/gnn_encoder.py) is a lighter in-repo port (2 layers → **96-D**) that only runs as a fallback when no cache file exists. If you're reading vector dimensions and they disagree, that's why.

**`HeteroGraphEncoder`**
- Per-node-type input projection (`Linear` → `LayerNorm`) over hashed text features
- 3 × `HGTConv` (Heterogeneous Graph Transformer), 4 attention heads, hidden 256
- Residual pass-through for node types with no incoming edges — prevents dead gradients
- Jumping-Knowledge: every layer's output concatenated → final `Linear` → L2-normalized

**`LowRankBilinearDecoder`** — link scorer factored as `(z_src @ U) · (z_dst @ V)` at rank 32. Far fewer parameters than a full bilinear head, which matters when a relation like `CALLS` has 48 edges in total.

**Training strategy**
- **Supervision isolation** — loss is computed on semantic relations only (`CONTAINS`, `IMPLEMENTS`, `HAS_PARAM`, `CALLS`). `EXPLAINS` and `REFERENCES` — 91% of all edges — carry messages but never supervise, so the model isn't rewarded for memorizing "doc page mentions doc page".
- **Hard negative sampling** — degree-weighted, filtered against true positives.
- **Gradient clipping** at `max_norm=2.0` to stabilize HGT attention.

**Link-prediction results** (validation, best epoch of 87 — from `training_summary.json`)

| Relation | ROC AUC | Accuracy | Positives |
|---|---:|---:|---:|
| `API_Endpoint → CONTAINS → API_Function` | 1.000 | 1.000 | 22 |
| `API_Class → CONTAINS → API_Method` | 0.863 | 0.833 | 27 |
| `API_Endpoint → CONTAINS → API_Class` | 0.811 | 0.857 | 14 |
| `API_Endpoint → IMPLEMENTS → CodeSnippet` | 0.672 | 0.650 | 234 |
| `API_Method → HAS_PARAM → API_Parameter` | 0.541 | 0.698 | 48 |
| `API_Function → HAS_PARAM → API_Parameter` | 0.523 | 0.683 | 63 |
| **Overall** | **0.668** | **0.701** | — |
| *Held-out test* | *0.657* | *0.672* | — |

Reading these honestly: containment structure is learned well, `HAS_PARAM` is barely above chance, and the 1.000 on `CodeSnippet → CALLS → API_Function` is flagged `insufficient_data` (4 positives) — ignore it. Retrieval quality is carried by containment edges plus the lexical anchors, not by parameter prediction.

---

## 🛡️ Validation (C0–C5)

[`ActiveValidator`](src/integration_pipeline/validator.py) runs **five** checks. There is no C4 — the numbering is historical.

| Check | What it actually verifies |
|---|---|
| **C0** | Code parses as an AST, every `import` resolves via `importlib.util.find_spec`, and no name is referenced that isn't imported, defined, or a builtin. |
| **C1** | If the code touches CUDA at all, it's guarded by `if torch.cuda.is_available()`. |
| **C2** | GPU-path alignment: when `--target-hardware` implies a GPU, the code must actually move something to CUDA. |
| **C3** | `torch` is importable in the current runtime. |
| **C5** | **Compile probe.** Only runs if the code claims to compile something. First it rejects known graph-break patterns anywhere in the source (`.item(`, `print(`, an explicit `torch._dynamo.graph_break(`). Then it writes the code to a temp file, monkey-patches `torch.compile` to `backend='eager'`, executes it in a subprocess under `TORCH_LOGS=graph_breaks`, and fails on a logged graph break, a runtime exception, or a non-zero exit. Code with no compile claim passes trivially. |

C5 distinguishes **your toolchain failing** from **the code being wrong**: clang/Xcode/linker/inductor errors on macOS are downgraded to `skipped` rather than `fail` (`c5_mode="auto"`; use `"strict"` to disable that). In scoring, a `skipped` check earns **0.5**, not a free pass.

**Self-healing** lives in [`CombinedPipeline`](src/integration_pipeline/pipeline.py) — up to 3 targeted repair iterations (insert `import torch`, add a device guard and rewrite `.cuda()` → `.to(device)`, promote a GPU path, strip graph-break patterns), re-validating after each. Note that the benchmark scripts **do not** invoke self-healing; they score raw first-pass output.

---

## 🏆 Benchmark

Same model, same questions, same grader — the only variable is whether the graph context is present.

| | Structural-Coder | Standalone LLM |
|---|---|---|
| Retrieval | Graph-RAG over 24,485 nodes | none |
| Prompt | Top-5 grounded symbols + docs URLs | the bare question |
| Fully-qualified imports | from `display_name` | guessed |
| Validation | C0–C5 on every answer | scored identically, but nothing feeds back |

### Scoring

```
retrieval  = query keywords (stopwords removed) covered by the retrieved node text
grounding  = fraction of up to 12 query-relevant API_* symbols that appear in the answer
validity   = passed checks / total   (a "skipped" check counts 0.5)

final = 0.4 × retrieval + 0.6 × (0.5 × grounding + 0.5 × validity)
```

> **Read the headline number with this caveat.** The standalone model has `retrieval = 0` **by construction** — it has no graph to search — so 0.4 of the final score is unreachable for it. That's a fair description of the system-level difference, but it is *not* a claim that the LLM writes 2× worse code. For a like-for-like comparison of the generated code itself, read the **grounding** and **validity** columns, which both systems earn on identical terms.

### Recorded run — 10 queries, `llama3.1:8b`

| System | Avg final score |
|---|---:|
| 🏆 **Structural-Coder** | **0.65+** |
| `llama3.1:8b` standalone | 0.28 |

Won 10 / 10 queries. Scores move between runs — the LLM is sampled, and C5 outcomes depend on your local toolchain — so treat these as a recorded run rather than a constant, and regenerate your own with:

```bash
python benchmark/run_comparison.py --models llama3.1:8b
# → benchmark/outputs/comparison.json  +  comparison_report.md
```

`benchmark/outputs/` is regenerated per run and is not committed.

---

## 📁 Repository map

```
Structural-Coder/
├── data/                              # the knowledge graph (committed)
│   ├── nodes.csv                      #   24,485 nodes  — Id, Label, Name, URL
│   └── edges.csv                      #   47,958 edges  — Source, Target, Type
│
├── outputs/                           # GNN artifacts (see table above)
│   └── gnn_embeddings.jsonl           #   ← the only file inference needs
│
├── src/
│   ├── graph_rag/                     # retrieval engine
│   │   ├── gnn_encoder.py             #   HGT encoder, hashed features, embedding loaders
│   │   └── retriever.py               #   GraphRAGRetriever — anchors → GNN → re-rank
│   ├── integration_pipeline/          # loading + validation
│   │   ├── graph_loader.py            #   CsvGraph, Node, Edge, one_hop/multi_hop
│   │   ├── retriever.py               #   lexical-only baseline retriever
│   │   ├── validator.py               #   ActiveValidator (C0–C5) + targeted repairs
│   │   └── pipeline.py                #   CombinedPipeline — retrieval + self-heal loop
│   └── research_pipeline/
│       └── pipeline.py                #   CsvFirstResearchPipeline — the 5-step orchestrator
│
├── benchmark/
│   ├── interactive_comparison.py      # type a query, see both answers side by side
│   ├── run_comparison.py              # batch benchmark + markdown report
│   └── queries/{queries,queries_50}.json
│
├── notebooks/gnn_encoder_improved.ipynb  # source of the committed 256-D embeddings
├── creating_embed.ipynb                  # earlier embedding exploration
├── tests/test_graph_rag.py               # 18 tests over a tiny synthetic graph
└── scripts/                              # ⚠️ README only — no runner script committed yet
```

---

## 🧩 Use it as a library

```python
from src.research_pipeline.pipeline import CsvFirstResearchPipeline

pipe = CsvFirstResearchPipeline(
    nodes_csv="data/nodes.csv",
    edges_csv="data/edges.csv",
    embedding_cache="outputs/gnn_embeddings.jsonl",
)

pipe.step3_gnn_training()          # loads the cache; only trains if it's missing

# Retrieval only — no LLM required
ctx = pipe._gnn_retriever.retrieve("gradient checkpointing for large models", top_k=10)
for node in ctx.nodes[:5]:
    print(f"{node.label:<14} {node.name}")

# Full round trip: retrieve → prompt Ollama → return the answer
report = pipe.step4_ollama_integration(
    query="compile-safe transformer block",
    model="llama3.1:8b",
)
print(report.details["answer"])
```

<details>
<summary><b>Actual output of the retrieval block above</b></summary>

```
step3: {'status': 'loaded_from_cache', 'nodes_enriched': 1802, ...}

API_Method     torch.distributed.fsdp.fully_shard.FSDPModule.set_requires_gradient_sync
API_Function   torch.autograd.get_gradient_edge
API_Method     torch.distributed.fsdp.fully_shard.FSDPModule.set_gradient_divide_factor
API_Class      torch.autograd.GradientEdge
API_Endpoint
```

Note the last row: `API_Endpoint` nodes are documentation URLs with empty `Name` fields. That's exactly why the re-ranker demotes them by −0.5 and the prompt builder falls back to deriving a name from the URL.

</details>

Validate any code string on its own:

```python
from src.integration_pipeline.validator import ActiveValidator

report = ActiveValidator().validate(code, target_hardware="H100")
print(report.passed_strict)                                   # skips do NOT count as passes
for c in report.checks:
    print(f"{c.level}: {c.status:<8} {c.details}")
```

Or run the full **ablation** — GNN retrieval vs. lexical-only, on the same queries and the same grader:

```python
result = pipe.run_ablation_experiment(
    queries=["flash attention with fallback", "fsdp fully sharded data parallel setup"],
    model="llama3.1:8b",
)
```

---

## ✅ Tests

`pytest` isn't in `requirements.txt` — install it separately:

```bash
pip install pytest
pytest tests/ -v
```

18 tests over a 5-node synthetic graph, covering feature hashing determinism, tensor-data shapes, negative sampling (verifying positives are excluded), a short training run, save/load round-trips, cache-version hashing, and retriever output shape. Fast — no real graph, no LLM.

---

## 🔧 Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Ollama unavailable, returning retrieval-grounded fallback summary` | `ollama serve` isn't running, or isn't on `127.0.0.1:11434`. The pipeline degrades instead of crashing, so watch for this string in the output. |
| `[Ollama ERROR] …` in benchmark rows | Same cause — the answer text is the error, and it scores ~0. |
| `Warning: PT <type> has N vectors but CSV has M nodes — skipping` | `gnn_embeddings.pt` is out of sync with `nodes.csv`. Use the `.jsonl` cache. |
| Every C5 check reports `skipped` | Expected on macOS without a working C++ toolchain. Pass `ActiveValidator(c5_mode="strict")` if you want those to fail loudly instead. |
| C2 fails on perfectly good CPU code | `--target-hardware` defaults to `H100`, which *requires* a GPU path. Use `--target-hardware cpu`. |
| Startup takes a few seconds | Parsing the ~134 MB JSONL cache. No training is happening — `status: loaded_from_cache` in the step-3 report confirms it. |
| `torch-geometric` install errors | Install `torch` first, then `torch-geometric` — PyG builds against the installed torch version. |

---

## 📌 Known gaps

- **No text encoder.** Queries reach the graph only through keyword matching, so a question phrased entirely in synonyms ("speed up my model" → `torch.compile`) will miss. This is the single highest-value thing to fix.
- **`HAS_PARAM` link prediction is near chance** (AUC 0.52–0.54), so parameter-level retrieval isn't trustworthy yet.
- **The benchmark's opponent is handicapped on `retrieval` by construction** — see the caveat above.
- **Self-healing isn't wired into the benchmark path**, so the reported validity understates what the full `CombinedPipeline` can reach.
- **`scripts/` documents a `run_research_pipeline.py` that isn't committed**; use the library snippet above or the benchmark scripts.
- **`neo4j` in `requirements.txt`** is needed only to re-export the graph inside the notebook, not to run anything in `src/`.

---

## 👤 Authors

| | |
|---|---|
| **Amitesh Sinha** | Benchmarking, pipeline integration, evaluation engine |
| **Rahul Anand** | GNN architecture |
| **Mohit** | Validation pipeline, data engineering |
