# Paper 131 — Recommended Changes to `draft1`

Companion to [`revision_findings.md`](revision_findings.md), which holds the experimental data.
Every claim below was checked against the code on branch `feature/full-integration`.

Priority key: **P0** = factual error a reviewer can verify and that damages credibility · **P1** = required by reviewers · **P2** = strengthens the paper · **P3** = polish.

---

## 0. Priority summary

| # | Change | Priority | Section |
|---|---|---|---|
| 1 | Validation section describes a check that does not exist (C4) and misdescribes C0–C5 | **P0** | V.A, I, Abstract |
| 2 | Node features: paper says 384-D MiniLM in one place, 1024-D hash in another | **P0** | III.B vs IV.B |
| 3 | "Each query scoring is deterministic" — it was not | **P0** | VII.C |
| 4 | Training epochs listed as 20; actual run was 87 | **P0** | Table I |
| 5 | Supervision claims 6 relations; only 4 are supervised | **P0** | VI.B |
| 6 | Per-relation explanation is inverted (frequency vs accuracy) | **P0** | VIII.A |
| 7 | Replace 2-query Table II with 50-query × 5-seed results | **P1** | VIII.B, Table II |
| 8 | Add baselines table (lexical RAG, random, BM25) | **P1** | VII.A, VIII |
| 9 | Add statistical validation | **P1** | VIII, new subsection |
| 10 | Add compilation-success and execution-accuracy metrics | **P1** | VI.D, VIII |
| 11 | Soften/qualify grounding and "much better" claims | **P1** | Abstract, VIII.C, X |
| 12 | REPLACES / version-enforcement claim is unsupported | **P1** | IX.A |
| 13 | Redraw Fig. 1 — unreadable at print size | **P1** | Fig. 1 |
| 14 | Grammar, contractions, spelling consistency | **P1** | throughout |
| 15 | Explain the 0.30 ceiling on System A's score | **P2** | VI.D |
| 16 | Expand limitations with measured data | **P2** | IX.C |

---

## 1. P0 — Factual corrections (do these first)

These are the most damaging category: a reviewer with repository access can verify each one, and R2 already has High confidence.

### 1.1 The validation section describes a check that does not exist

**Paper (§V.A)** lists six checks: C0 Import Completeness, C1 Syntax Validity, C2 API Resolution, C3 Compile Safety, C4 Device Guard, C5 Mixed Precision Safety. The abstract, §I contributions, and §VI.D all repeat "six".

**Code (`src/validator.py`)** returns **five** checks, and every description is misassigned:

| Paper says | Code actually does |
|---|---|
| C0 Import Completeness | **C0** = syntax (`ast.parse`) **+** import resolution **+** unbound-symbol check — the paper's C0, C1 and C2 are all one check |
| C1 Syntax Validity | **C1** = CUDA fallback guard (what the paper calls C4) |
| C2 API Resolution | **C2** = GPU path alignment vs `TARGET_HARDWARE` |
| C3 Compile Safety | **C3** = `find_spec("torch")` — a host-environment probe |
| **C4 Device Guard** | **does not exist** — `grep '"C4"' src/validator.py` returns 0 hits |
| C5 Mixed Precision Safety | **C5** = `torch.compile` graph-break detection |

**Action.** Rewrite §V.A against the actual implementation. Change "six" → "five" in the Abstract, §I (contribution 4), §V.A, and §VI.D. Suggested replacement:

> **C0 — Static Correctness.** The code is parsed with Python's `ast` module; imports are resolved against the installed environment and unbound symbols are reported. Failure indicates the code cannot compile.
> **C1 — Device Guard.** CUDA usage must be guarded by `torch.cuda.is_available()`.
> **C2 — Hardware Path Alignment.** Queries implying GPU execution should produce a CUDA path.
> **C3 — Runtime Availability.** Confirms `torch` is importable in the probe environment. Reported for transparency but excluded from scoring, as it describes the host rather than the generated code.
> **C5 — Compile Safety.** Code claiming `torch.compile` is executed in a subprocess under `TORCH_LOGS=graph_breaks` to detect graph breaks.

If you adopt the new execution probe from the revision, add:

> **EXEC — Execution.** The generated code is always executed in an isolated subprocess with a timeout. Unlike C5, which passes any code making no compile claim, EXEC verifies the program actually runs.

### 1.2 Node features are described two different ways

- **§III.B:** "Raw text embeddings (384 dimensions using `all-MiniLM-L6-v2` model) were computed and stored back into the nodes inside Neo4j"
- **§IV.B:** "input text features (1024-dimensional hash projections)"

These contradict each other, and **only the second is true**. `grep -rn "384\|MiniLM" src/` returns nothing; `outputs/hetero_metadata.json` reports `feature_dim: 1024`; `GNNQueryPredictor._hash_text` builds features by md5-hashing whitespace tokens into 1024 bins.

**Action.** Delete the MiniLM sentence from §III.B. State the featurisation honestly in §IV.B — this also sets up your limitations section:

> Node and query text are encoded with a 1024-dimensional hashing featuriser (md5 of whitespace-delimited tokens, L2-normalised). This is deliberately lightweight and dependency-free, but it is a bag-of-tokens representation: it carries no distributional semantics, and morphological variants hash to unrelated bins. §IX.C discusses the consequences.

### 1.3 "Each query scoring is deterministic" is false

**§VII.C** claims determinism. Before this revision, `call_ollama` sent **no `options` block**, so generation used Ollama's default temperature (0.8) with a random seed. Every published number came from a single unseeded sample.

**Action.** Replace with the actual protocol:

> Each configuration is run with five fixed seeds (1–5) at temperature 0.8 via Ollama's `options` block. Results are averaged within query across seeds before aggregation, and between-seed variance is reported separately (§VIII).

This is also your strongest answer to R1's "statistical validation missing".

### 1.4 Training epochs

**Table I** lists "Training Epochs 20". `outputs/training_summary.json` contains **87** epochs of history (`EPOCHS: int = 20` in `config.py` is the default, not what was run).

**Action.** Correct to 87, or state "20 configured, 87 run with early stopping" if that is what happened.

### 1.5 Supervised relation types

**§VI.B:** "The relation types used in supervision are IMPLEMENTS, CONTAINS, HAS_PARAM, CALLS, RELATED_TO, and REPLACES."

Actual `supervised_edge_types` cover only **four** relations: `CALLS`, `CONTAINS`, `HAS_PARAM`, `IMPLEMENTS`. `RELATED_TO`, `REPLACES`, `EXPLAINS` and `REFERENCES` are **message-passing only — never supervised**.

**Action.** Correct the list to four. This matters because §IX.A's version-enforcement argument rests on `REPLACES`, which receives no training signal (see §3.2 below).

### 1.6 The per-relation explanation is backwards

**§VIII.A:** "the model performs best on CONTAINS and IMPLEMENTS edges which makes sense since these appear more frequently."

The data says the opposite:

| Relation | val positives | ROC AUC | Hits@10 |
|---|---|---|---|
| API_Endpoint CONTAINS API_Function | 22 | 1.000 | 1.000 |
| CodeSnippet CALLS API_Function | **4** | 1.000 | 1.000 |
| API_Class CONTAINS API_Method | 27 | 0.863 | 0.889 |
| API_Endpoint CONTAINS API_Class | 14 | 0.811 | 0.929 |
| **API_Endpoint IMPLEMENTS CodeSnippet** | **234** | 0.672 | 0.120 |
| API_Function HAS_PARAM API_Parameter | 63 | 0.523 | 0.000 |
| API_Method HAS_PARAM API_Parameter | 48 | 0.541 | 0.021 |

`IMPLEMENTS` is the **most frequent** relation and among the **worst** performing. The high-AUC relations are the **rarest** (4–27 positives), where perfect scores are not meaningful.

**Action.** Replace Table I's single aggregate with this per-relation table and rewrite the explanation:

> Aggregate ROC AUC (0.668) masks substantial per-relation variation. The `HAS_PARAM` relations perform at chance (AUC 0.523/0.541, Hits@10 ≈ 0), while relations with near-perfect scores have only 4–27 validation positives, too few to support strong conclusions. The most frequent supervised relation, `IMPLEMENTS` (234 positives), achieves Hits@10 of only 0.120. With 412 validation positives in total, link-prediction supervision is the principal bottleneck.

---

## 2. P1 — Results section rewrite

### 2.1 Replace Table II

Delete the 2-query table and the "106% improvement" claim. Replace with:

**Table II — System comparison (50 queries × 5 seeds = 1,250 generations)**

| Method | Compile | Execution | Validity | Retrieval | Grounding | Final |
|---|---|---|---|---|---|---|
| A — Standalone LLM | 56.8 | 27.2 | 74.2 | 0.00 | 0.00 | 0.223 |
| **B — Graph RAG (Ours)** | **71.6** | **32.8** | **78.0** | 0.305 | 0.130 | 0.395 |
| C — Lexical RAG | 66.0 | 30.4 | 76.0 | 0.069 | 0.278 | 0.339 |
| D — Random retrieval | 64.4 | 30.4 | 76.1 | 0.050 | 0.143 | 0.291 |
| E — BM25 (no graph) | 61.2 | 25.2 | 74.1 | 0.358 | 0.335 | 0.466 |

### 2.2 Add a statistical-validation subsection

**Table III — Paired comparisons on compilation success (Holm–Bonferroni corrected, n = 50 queries)**

| Contrast | Δ | 95% CI | Cohen's dz | p adj |
|---|---|---|---|---|
| **A → B** | **+14.8** | [+7.6, +22.4] | 0.55 | **0.003** |
| A → C | +9.2 | [+0.4, +18.0] | 0.29 | 0.53 |
| A → D | +7.6 | [+0.4, +14.8] | 0.29 | 0.51 |
| B → C | −5.6 | [−12.8, +1.6] | −0.21 | 1.00 |
| B → D | −7.2 | [−13.2, −1.2] | −0.34 | 0.27 |
| B → E | −10.4 | [−18.0, −3.2] | −0.40 | 0.10 |

Accompanying text:

> Systems were compared with paired t-tests and Wilcoxon signed-rank tests over the 50 query means, with 95% bootstrap confidence intervals and Holm–Bonferroni correction across all pairwise comparisons. System B improves compilation success over the unaugmented baseline by 14.8 points (dz = 0.55, p = 0.003 corrected). Differences between B and the retrieval baselines are directionally consistent but do not reach significance at this sample size.
>
> Between-seed standard deviation (34.9 for System B on compilation success) exceeds between-query standard deviation (32.8), indicating that run-to-run sampling variance of the language model is the dominant source of noise. Single-sample benchmarks cannot separate this from genuine effects.

### 2.3 Add compile/execution definitions to §VI.D

> **Compilation success** is the proportion of generated programs passing C0 (parse, import resolution, symbol binding). **Execution success** is the proportion that run to completion in an isolated subprocess without raising. Execution success measures that a program runs, not that its output is correct; establishing the latter would require per-task reference tests, which we leave to future work.

Add the ceiling explanation:

> Because `S_final` assigns weight `w_r = 0.4` to retrieval, any system that performs no retrieval is bounded above by 0.30 regardless of code quality. The composite is therefore reported as a retrieval-aware secondary metric; compilation success, execution success and validity — computed identically for all systems — are the primary endpoints.

### 2.4 Update §VII.A and §VII.B

§VII.A now lists five systems (A, B, C lexical RAG, D random control, E BM25). §VII.B: the benchmark is 50 queries, not 10 with 2 reported. §VII.C: hardware is a single consumer GPU (RTX 5070 Ti Laptop, ~47 tok/s), not CPU.

Justify the two new controls in one sentence each:

> **System D (random retrieval)** supplies the same number of graph nodes selected uniformly at random, isolating how much of the benefit derives from context *content* rather than context *presence*. **System E (BM25)** ranks the same node text by Okapi BM25 without using edges, isolating the contribution of graph structure.

---

## 3. P1 — Claims that must be softened or removed

### 3.1 Grounding

The Abstract, §VIII, and §X claim improved grounding. Measured grounding: **B = 13.0%, C_lexical = 27.8%, E_bm25 = 33.5%, D_random = 14.3%.** B is *below* both lexical baselines and statistically indistinguishable from random (dz = −0.08).

**Action.** Remove grounding from the claimed improvements. Reframe:

> Grounding — the proportion of retrieved API names appearing verbatim in generated code — does not track code quality in our results. System E attains the highest grounding (0.335) with the lowest execution success (25.2%), while System B attains lower grounding (0.130) with the highest compilation and execution rates. We therefore treat grounding as a diagnostic of retrieval–generation overlap rather than a quality measure.

### 3.2 The REPLACES / version-enforcement argument (§IX.A)

The claim that deprecated APIs are mapped to modern replacements is unsupported: the graph contains only **7 `DeprecatedAPI` nodes**, `REPLACES` is **never supervised**, and no experiment tests the behaviour.

**Action.** Either mark it explicitly as a design affordance rather than a result —

> The schema supports version-constraint enforcement through `DeprecatedAPI` nodes and `REPLACES` edges. We note this as a design affordance: the current graph contains only 7 deprecated-API nodes, `REPLACES` is used for message passing but not included in the link-prediction supervision, and no benchmark query exercises this path. Evaluating it requires a deprecation-specific benchmark, which we leave to future work.

— or remove the subsection. Do not leave it stated as demonstrated.

### 3.3 "Much better than ... simple keyword retrieval" (Abstract)

Now measurable: B vs C_lexical on compile is +5.6 points, **p = 1.00** after correction. Not supported.

**Action.** "consistently outperforms an unaugmented LLM baseline, and performs comparably to or better than lexical retrieval baselines."

### 3.4 "These results confirm that graph-grounded retrieval clearly reduces structural hallucination" (§VIII.C)

Two anecdotes cannot confirm this. Retain the examples as qualitative illustration and downgrade the verb to "illustrate". If you want a quantitative hook, the hallucinated-import finding is genuinely yours: generated code imported non-existent packages (`flash`, `torchfx`, `pytorch2torchscript`, `custom_compiler`, `torchdynamo`), which the EXEC probe now separates cleanly from environment-induced failures.

### 3.5 §IV.B — OUT_DIM inconsistency

"The shipped model uses 256-dimensional output but the default `OUT_DIM` is 96." Reporting a default that contradicts the shipped artefact invites confusion. State 256 and fix `config.py`.

---

## 4. P1 — Figure 1

R2: "Diagram is not clear." At print size the figure is illegible — text is sub-point-size and the panel structure cannot be read.

**Action.**
- Redraw at single-column width or promote to a full-width figure with a readable font (≥ 7 pt).
- Split into two panels: (a) offline graph construction + HGT training; (b) online retrieval → prompt → generation → validation.
- Mark clearly which arrows are offline (one-time) and which are per-query.
- Include the five systems (A–E) as labelled retrieval variants, so the ablation is visually explained.
- Expand the caption to state what a reader should take away, addressing R1's "figures and tables require better interpretation".

---

## 5. P1 — Writing

Both reviewers flagged this; R2 quoted specific examples.

**Contractions** — expand all: `dont` → "do not" (~8 occurrences), `doesnt`, `wont`, `its` (possessive/contraction confusion, §II.B), `Python's` is correct.

**Informal phrasing:**

| Current | Suggested |
|---|---|
| "suppose to work" | "is intended to be used" |
| "create a big problem" | "poses a significant challenge" |
| "really not enough" | "insufficient" |
| "works okay" | "performs adequately" |
| "a lot of new things" | "substantial changes" |
| "something called prize-collecting Steiner tree" | "a prize-collecting Steiner tree formulation" |
| "fancy hardware" | "specialised hardware" |
| "wont work the same way" | "is not behaviour-preserving" |
| "which makes sense since" | "consistent with" |

**Spelling consistency:** "heterogenous" appears in the Abstract and §I contribution 1; "Heterogeneous" elsewhere. Standardise on **heterogeneous**. Also "categorise" (§II.B) → "categorize" if using US spelling elsewhere.

**Grammar:** "code snippets *implements* concepts" → "implement" (§I). "this create a big problem" → "creates" (§I).

**Tense:** the paper mixes passive past ("was developed", "was built") with present. IEEE style prefers past tense for what you did, present for what the system does. Make it consistent.

---

## 6. P2 — Limitations section (§IX.C)

Currently three sentences and ends with "the full 50-query evaluation and proper statistical testing remain as future work" — **which is now done and must be removed.**

Suggested replacement:

> **Retrieval quality.** Mean retrieval score is 0.305 and never exceeds 0.60 on any query; three of 50 queries return no relevant node. Retrieval is bimodal, performing well when query terms match API names (`flash attention` → `scaled_dot_product_attention`) and poorly otherwise (`AMP grad scaler` fails to retrieve `GradScaler`).
>
> **Contribution of the learned component.** System D (random retrieval) attains 64.4% compilation success versus System B's 71.6% and the baseline's 56.8%, so roughly half the improvement over the unaugmented baseline is attributable to the presence of API context rather than its selection. The difference between B and D is not significant after correction (p = 0.27). An IDF-weighted subword variant of the lexical boost produced no retrieval improvement (Δ = +0.3, p = 0.83) and degraded compilation success, indicating that the lexical component rather than the learned decoder drives current retrieval performance.
>
> **Query representation.** Queries are encoded by hashing rather than by a semantic model, and the decoder is trained on node-to-node link prediction rather than query-to-node relevance — the task performed at inference. Replacing the featuriser with a text encoder and adding query-to-API supervision are the most promising directions for improvement.
>
> **Supervision scale.** Link-prediction supervision comprises 412 validation positives across four relation types, with two performing at chance.
>
> **Evaluation scope.** Execution success measures that programs run without raising, not that outputs are correct. Results use a single 8B model; behaviour with larger models is untested.

---

## 7. Response-to-reviewers letter — outline

| Reviewer point | Response |
|---|---|
| R1/R2: only 2 queries | Expanded to 50 queries × 5 seeds × 5 systems = 1,250 generations. Tables II–III. |
| R1: statistical validation | Paired t and Wilcoxon, bootstrap CIs, Cohen's dz, Holm–Bonferroni across all pairwise comparisons; between-seed variance reported. §VIII. |
| R1/R2: stronger baselines | Added lexical RAG (as R2 requested), plus random-retrieval and BM25 controls. §VII.A. |
| R2: compilation success, execution accuracy | Both added as primary endpoints. §VI.D, Table II. |
| R2: CodeBLEU | **Declined, with reasons** — requires ~50 reference implementations, and n-gram similarity correlates weakly with correctness for API-constrained synthesis where multiple correct solutions exist. Execution-based metrics adopted instead. |
| R2: human evaluation | Acknowledged as future work. |
| R1: limitations and scalability | §IX.C substantially expanded with measured data. |
| R1: figures/tables interpretation | Fig. 1 redrawn; all tables given interpretive captions. |
| R1/R2: language quality | Full copy-edit pass; contractions and informal register removed. |
| R2: diagram unclear | Fig. 1 redrawn at readable size, split into offline/online panels. |

Worth stating plainly in the letter: the expanded evaluation **changed some conclusions** — grounding improvements did not replicate at scale, and the advantage over retrieval baselines is not statistically separable at n = 50. Reviewers respond well to authors who report this themselves, and R2 already listed acknowledgement of limitations among the paper's strengths.

---

## 8. What NOT to change

- **The architecture.** No reviewer asked for a better GNN, and R2 explicitly listed "modest GNN performance" among the acknowledged limitations they considered a *strength*.
- **The scoring formula.** `S_final` ranks System B first under the original, corrected, and extended validity definitions alike (see `revision_findings.md` §6.2). Add the 0.30-ceiling explanation; do not redefine the metric.
- **The core claim.** "Graph retrieval improves PyTorch 2.x code synthesis over an unaugmented LLM" is now *better* supported than in the accepted version — +14.8 points, p = 0.003 corrected, versus a 2-query anecdote.
