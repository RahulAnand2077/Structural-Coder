# Revision notes — reviewer response

Every claim below was checked against the committed code and data on
`revision/reviewer-response`. File references are `path:line`.

**Read Part 1 first.** The reviewers did not have the source, so they could not
raise the most serious problem: several passages describe components that are not
implemented. Those must be corrected regardless of what else is done, because
they are not matters of emphasis or phrasing.

---

## Part 1 — Passages describing components that do not exist

### 1.1 The six validation checks (§V.A) — the system has five, with different meanings

The paper defines C0 Import Completeness, C1 Syntax Validity, C2 API Resolution
via `getattr`, C3 Compile Safety, C4 Device Guard, C5 Mixed Precision Safety, and
states "the final validity score is the average of all six checks."

`src/integration_pipeline/validator.py:53` emits **five** checks and there is no
C4 at all. What the levels actually do:

| Paper | Actual behaviour in `validator.py` |
|---|---|
| C0 Import Completeness | AST parse **and** import resolution via `importlib.util.find_spec` **and** unresolved-name detection — the paper's C0 and C1 combined (`_c0`, line 118) |
| C1 Syntax Validity | *(no such check — folded into C0)*. C1 is the **CUDA guard**, the paper's C4 (line 144) |
| C2 API Resolution via `getattr` | **Not implemented.** C2 tests whether the code moves work to CUDA when `--target-hardware` implies a GPU (line 146). No `getattr` resolution of `torch.*` symbols exists anywhere |
| C3 Compile Safety | C3 tests only whether `torch` is importable in the current runtime (line 158) |
| C4 Device Guard | **No C4 exists.** The numbering skips it |
| C5 Mixed Precision Safety | **Not implemented.** No dtype, `float16` or `bfloat16` check exists in the file. C5 is the `torch.compile` graph-break probe — the paper's C3 (line 162) |

Consequently `Svalidity` in Eq. (6) averages five checks, not six.

**Where this came from.** `src/integration_pipeline/README.md` documents exactly
these six checks with exactly these meanings — "C2 API Existence: Do the PyTorch
functions called actually exist?", "C5 Dtype Safety: Are data types mixed
safely?". The paper appears to have been written from that README rather than
from `validator.py`. The README is stale: it also cites 96-dimensional
embeddings, an `artifacts/research_gnn_embeddings.json` cache and notebooks that
are not committed. All nine sub-READMEs carry the same drift and are corrected on
this branch, so the next draft has a trustworthy source.

**Action.** Rewrite §V.A against the code. Replacement text is in §4.1 below.
Claiming an API-resolution check and a mixed-precision check that do not exist is
the single highest-risk item in the submission.

### 1.2 `GNNQueryPredictor` and Eq. (1) (§IV.C, §IV.D) — no such component

§IV.C describes a `GNNQueryPredictor` that hashes the query to 1024 dimensions,
projects it through the trained per-type input projection, and scores it against
node embeddings with the bilinear decoder, presented as Eq. (1). §IV.D calls this
"the default benchmark mode."

`grep -rn "GNNQueryPredictor"` over the whole repository returns nothing. The
class does not exist, and no code path embeds the query.

This was a deliberate removal, not an oversight — commit `f34ef70`,
*"fix(retrieval): convert md5 query embeddings strictly to topological center
retrieval"*. The reason is recorded in `src/graph_rag/retriever.py:52`:

> Topological embeddings do NOT contain English, they map Graph coordinates!
> We must use strict Lexical matching to find the initial entry points.

What actually runs (`GraphRAGRetriever.retrieve`, `retriever.py:50`): lexical
anchor discovery over all 24,485 nodes → mean anchor vector → cosine over the
256-D embeddings → 1-hop expansion → composite re-rank. The query is never
embedded; the GNN is entered through lexical anchors.

**Action.** Delete §IV.C and Eq. (1). Fold the real four-phase mechanism from
§IV.D into a single retrieval subsection, and say plainly that no text encoder
exists — the absence is a genuine design constraint and a strong motivator for
future work, but it cannot be presented as a query encoder.

### 1.3 Version-drift handling via `REPLACES` (§IX.A) — not implemented

§IX.A states that "whenever the retriever finds an old deprecated node it can
follow the edge to find the modern replacement," and the abstract and
introduction present version drift as the paper's central problem.

No code path in `src/` or `benchmark/` references `REPLACES`, `DeprecatedAPI` or
deprecation in retrieval or validation. The only occurrence is
`gnn_encoder.py:214`, where `REPLACES` is listed among supervision relations for
link-prediction **training**. At retrieval time the 1-hop expansion
(`retriever.py:81`) treats every relation identically — a `REPLACES` edge is
walked exactly like an `EXPLAINS` edge, with no special handling.

Scale also undercuts the claim: the graph holds **7** `DeprecatedAPI` nodes and
**7** `REPLACES` edges out of 47,958.

**Action.** This is the paper's headline contribution, so it needs one of two
honest resolutions:
- **(a)** Implement it. A deprecation-aware expansion step is perhaps 30 lines:
  when a retrieved node has label `DeprecatedAPI`, follow its outgoing `REPLACES`
  edge and promote the successor. Then measure it — though with 7 edges the
  evaluation will be anecdotal.
- **(b)** Reframe. Present the typed schema as *infrastructure that makes
  version-constraint enforcement expressible*, state that the current system does
  not yet exploit it, and move it to future work.

Option (b) is the safer choice for this revision cycle. Whichever is chosen, the
abstract and §I must stop implying the mechanism is operational.

### 1.4 Repair-loop levels (§V.B)

§V.B describes "import injection for C0, device guard wrapping for C4, and
compile-safe refactoring for C3." In `validator.py:67` the repairs are keyed to
C0 (import), C1 (device guard), C2 (GPU path) and C5 (graph-break removal). There
is no C3 or C4 repair, matching the numbering problem in §1.1.

---

## Part 2 — Factual corrections

| # | Location | Paper says | Code / data says | Source |
|---|---|---|---|---|
| 2.1 | Table I | HGT Layers **2** | **3** | `notebooks/gnn_encoder_improved.ipynb`, `num_layers: int = 3`. The 2-layer default in `src/graph_rag/gnn_encoder.py:33` is a lighter port that did **not** produce the shipped embeddings |
| 2.2 | Table I | Training Epochs **20** | **87** epochs run, configured for 400 with early stopping | `outputs/training_summary.json`, `len(history) == 87`. 20 is the unused `src/` default |
| 2.3 | §III.B | "384 dimensions using all-MiniLM-L6-v2" | **1024** dimensions, `mxbai-embed-large-v1` | `outputs/hetero_metadata.json` `feature_dim: 1024`; `creating_embed.ipynb` logs show mxbai. §IV.B already says 1024, so the paper contradicts itself |
| 2.4 | §IV.B | "two HGT layers … concatenate outputs from both layers" | 3 layers; JK concatenates the input projection **and** all 3 layer outputs (4 tensors, `jk_dim = hidden*(1+num_layers)`) | `gnn_encoder.py:66` |
| 2.5 | §VI.B | Supervision includes `RELATED_TO`, `REPLACES` | Configured, but they contribute ~nothing: 4 and 7 edges respectively, and neither appears in `best_thresholds` | `outputs/training_summary.json` |
| 2.6 | Table II | "average over 2 benchmark queries"; one is "cyclic LR scheduler" | That query is not in `queries.json`; it is #22 of `queries_50.json`. The two-query set is ad hoc | `benchmark/queries/` |
| 2.7 | §VIII.C | System B "correctly retrieved `toggle_collection_dynamic`, `proxy`, `define`" for dynamic shapes | These are not the dynamic-shapes APIs. The correct symbols are `torch._dynamo.mark_dynamic` or `torch.compile(dynamic=True)`. Measured retrieval for this query returns five unnamed documentation URLs | reproduce with `python benchmark/evaluate.py --no-llm` |
| 2.8 | Abstract, §X | "performs much better than … simple keyword retrieval methods" | No lexical-RAG number appears anywhere in the paper. Table II compares only System A and System B | — |

### 2.9 The baseline is scored with a different formula and cannot win

§VII.D gives System B `Sfinal = 0.4·Sretrieval + 0.6·(0.5·Sgrounding + 0.5·Svalidity)`
but System A `SA = 0.3 × Svalidity`.

System A is therefore capped at **0.30** while System B ranges to **1.00**.
System B can emit code that fails half its checks and score
`0.4·1.0 + 0.6·0.25 = 0.55`, still beating a System A answer that passes
everything. The reported 0.37 vs 0.18 and "106% improvement" measure the scoring
asymmetry as much as any system difference.

This is the most likely single cause of a reject on methodology, and it is
independent of every other issue here.

**Action.** Score all systems with one formula. `benchmark/evaluate.py` now does
this and reports two numbers: `final` (includes retrieval, where the no-retrieval
baseline scores 0 by construction — state this explicitly) and `final_gen`
(`0.5·grounding + 0.5·validity`, the like-for-like comparison of generated code).
Lead with `final_gen` and report `final` alongside it.

---

## Part 3 — What is now available for each reviewer point

### R1 — Evaluation too limited (2 queries)

`benchmark/evaluate.py` runs the 50-query set with `--samples N` repetitions to
expose LLM sampling variance, reports percentile-bootstrap 95% CIs on every mean,
and runs a paired bootstrap plus a Wilcoxon signed-rank test against the proposed
system.

```bash
python benchmark/evaluate.py --no-llm                  # retrieval only, no Ollama needed
python benchmark/evaluate.py --samples 3               # full run, 50 queries x 3 systems
python benchmark/evaluate.py --samples 3 --allow-exec  # adds execution accuracy
```

### R2 — Stronger baselines, especially lexical RAG

The lexical baseline was already implemented (`GraphRetriever`, used by
`step5_ablation_study`) but no number from it reached the paper. The harness now
runs `standalone`, `lexical_rag` and `graph_rag` side by side under one grader.

**Result, retrieval-only, 50 queries, no LLM required — this is a real and
defensible contribution:**

| Metric | lexical_rag | graph_rag | Δ | bootstrap p | Wilcoxon p |
|---|---|---|---|---|---|
| Recall@5 | 0.078 | **0.278** | +0.200 | <0.001 | 0.0015 |
| MRR | 0.106 | **0.264** | +0.158 | 0.0016 | 0.0014 |
| nDCG@10 | 0.268 | **0.421** | +0.153 | 0.061 | 0.0071 |

The GNN signal beats keyword-only retrieval by a wide and statistically
significant margin. This is a much stronger result to lead with than the
LLM-versus-LLM comparison, because both arms are retrieval systems measured on
identical terms with no scoring asymmetry.

### R3 — Standard metrics

| Reviewer asked for | Status |
|---|---|
| Compilation / success rate | **Implemented** — `check_compiles` (parse + import resolution), reported as `compiles` |
| Execution accuracy | **Implemented** — `check_executes` runs the snippet in a subprocess with a timeout, behind `--allow-exec` |
| Retrieval metrics | **Implemented** — Recall@k, MRR, nDCG@k against `ground_truth.json` |
| CodeBLEU | **Not implemented — needs reference solutions.** CodeBLEU scores a candidate against a *reference implementation*; none exist for these 50 queries. Someone must write 50 reference snippets first. Budget this honestly, or state in Limitations that CodeBLEU was not applicable without references and that execution accuracy was used instead — a defensible position for open-ended generation |
| Human evaluation | **Not implemented.** If feasible, the cheapest credible design is 2 annotators rating ~20 sampled outputs per system on a 3-point correctness scale, blind to system, reporting Cohen's κ |

### R7 — Limitations and scalability

Draft text is in §4.2 below, with measured numbers rather than generalities.

---

## Part 4 — Replacement text

### 4.1 §V.A, corrected

> **A. Staged Validation Checks**
>
> Generated code passes through five automated checks. The numbering is
> historical and contains no C4.
>
> - **C0 — Static resolution.** The snippet is parsed to an AST. Every `import`
>   is resolved with `importlib.util.find_spec`, and every loaded name must be
>   imported, defined in the snippet, or a builtin.
> - **C1 — Device guard.** If the code references CUDA, it must be guarded by
>   `torch.cuda.is_available()`.
> - **C2 — Hardware alignment.** When the target hardware implies a GPU, the code
>   must move work onto the device.
> - **C3 — Runtime availability.** `torch` must be importable in the executing
>   environment.
> - **C5 — Compile probe.** If the code claims to compile something, an explicit
>   `torch._dynamo.graph_break()` fails immediately; `.item()` and `print()` are
>   rejected only inside a compiled region. The snippet is then executed in a
>   subprocess with `torch.compile` forced to the eager backend under
>   `TORCH_LOGS=graph_breaks`, failing on a logged graph break, a runtime
>   exception, or a non-zero exit.
>
> Each check returns pass (1.0), skip (0.5) or fail (0.0), and `Svalidity` is
> their mean. Toolchain failures unrelated to code correctness — for example a
> missing C++ compiler on macOS — are recorded as skips rather than failures.

### 4.2 §IX.C Limitations, expanded

> **C. Limitations**
>
> *No text encoder.* Queries reach the graph only through keyword matching
> against node names and documentation URLs; the learned embeddings encode graph
> position, not natural language. A query phrased entirely in synonyms of its
> target API cannot retrieve it. This is the system's principal limitation.
>
> *Retrieval quality.* Over the 50-query benchmark the proposed retriever
> achieves Recall@5 of 0.278 and Recall@20 of 0.385 against annotated expected
> symbols. 88.9% of those symbols are present in the corpus in some form, so the
> gap is a ranking failure rather than a coverage failure. A contributing cause
> is that documentation URLs are scored as lexical evidence, letting doc pages
> outrank callable APIs: only 41.6% of the five prompt slots hold a callable
> `API_Class`, `API_Function` or `API_Method`.
>
> *Fixed documentation snapshot.* The graph is a static crawl. New or renamed
> APIs require a full re-crawl, re-embedding and re-training; there is no
> incremental update path. The system cannot answer for a PyTorch version other
> than the crawled one, which is a real constraint for a project whose stated
> motivation is version drift.
>
> *Link-prediction quality.* Overall validation ROC AUC is 0.668, but the
> ranking-sensitive metrics are far weaker: MRR 0.085 and Hits@1 0.046. Both
> `HAS_PARAM` relations sit near chance (AUC 0.52–0.54) with Hits@5 of exactly
> 0.0, so parameter-level retrieval is not usable. The perfect scores on
> `CodeSnippet→CALLS→API_Function` rest on 4 positive examples and are flagged
> `insufficient_data`. Retrieval quality is carried by containment edges and
> lexical anchors, not by the learned scorer as a whole.
>
> *Scalability.* Retrieval is a brute-force scan of all 24,485 nodes per query
> (~20 ms) plus a dense 24,485×256 matrix–vector product, and the graph is held
> in memory. This is adequate at the present scale but is linear in corpus size
> with no index; a multi-framework graph an order of magnitude larger would need
> an ANN index and a partitioned store. Training required a GPU; inference does
> not.
>
> *Benchmark scale.* 50 queries with annotated expected symbols, single-annotator
> ground truth. Generation results depend on a sampled 8B model, so per-query
> outcomes vary between runs; reported means carry bootstrap confidence intervals
> over repeated samples.

---

## Part 5 — Language

Reviewer 4 is correct and the problems are systematic, not occasional.

**Missing apostrophes throughout** — `dont` (≥8), `doesnt`, `wont`, `its` for
"it's", `thats`. Every one needs fixing.

**Misspelling** — "heterogenous" → **heterogeneous**, in the abstract and again
in the first contribution bullet. The word is central to the paper's title claim.

**Informal register.** Suggested replacements:

| Current | Replace with |
|---|---|
| "dont really match with the way PyTorch 2.x is suppose to work" | "do not conform to PyTorch 2.x conventions" |
| "this create a big problem for" | "this presents a significant challenge for" |
| "a lot of new things like" | "substantial additions including" |
| "These are not just small additions" | "These are not incremental additions" |
| "old 1.x code wont work the same way" | "PyTorch 1.x code no longer behaves equivalently" |
| "This works okay for simple question answering but its really not enough" | "This is adequate for question answering but insufficient" |
| "they dont have any edge semantics" | "they do not encode edge semantics" |
| "which dont require fancy hardware" | "which do not require specialised hardware" |
| "It showed that graph-structured context is better than flat-text" | "It demonstrated that graph-structured context outperforms flat text" |
| "improve factual accuracy quite a lot" | "substantially improves factual accuracy" |
| "did a big survey" | "presented a comprehensive survey" |
| "something called prize-collecting Steiner tree" | "a prize-collecting Steiner tree formulation" |
| "makes sense since these appear more frequently" | "is consistent with their higher frequency in the corpus" |
| "These results confirm that graph-grounded retrieval clearly reduces structural hallucination" | "These observations are consistent with reduced structural hallucination under graph-grounded retrieval" — two queries cannot confirm anything |

**Grammar.** "code snippets *implements* concepts" → "implement". "a old
autocast signature" → "an old". "Fig. 1 shows the overall system design" is fine;
"as shown in Fig. 1" is repeated three times — vary it.

**Tense.** The paper alternates between passive past ("A BFS web crawler was
developed") and present. Pick one; IEEE convention favours past tense for what
was done and present for what the system does.

---

## Part 6 — Figure 1 (Reviewer 5)

The current figure is a single wide, low-contrast sprawl of ~30 uniformly styled
boxes rendered at roughly 3 pt type in the two-column layout. Nothing indicates
reading order, and "System A" and "System B" are visually indistinguishable from
the offline training blocks.

Concrete fixes:

1. **Split it.** Two figures: Fig. 1 the offline pipeline (crawl → graph → HGT
   training → embedding cache), Fig. 2 the online pipeline (query → anchors →
   expansion → re-rank → prompt → LLM → validation). They are separate processes
   on separate timescales and do not belong in one frame.
2. **Make it portrait, single column.** The current landscape aspect forces the
   shrink that makes it unreadable.
3. **Differentiate the three systems** by fill, not position alone, with a legend.
4. **Annotate the arrows with data shapes** — `24,485 × 256`, `top-20`, `top-5`.
   The 20→5 truncation before the prompt is a real design decision and is
   currently invisible.
5. **Caption should interpret, not label.** State what the reader should take
   from it — that the query never enters the embedding space directly, and that
   only 5 of 20 retrieved nodes reach the prompt.

The same applies to the tables: Tables I and II have no interpretive text beyond
restating the numbers. Each needs a sentence saying what the reader should
conclude.
