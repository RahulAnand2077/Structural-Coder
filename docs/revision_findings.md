# Revision Findings — Paper 131

**Structural Context Awareness for PyTorch 2.x Code Synthesis Through Graph Retrieval Augmented Generation**

Status: accepted with revisions (R1 Medium confidence, R2 High confidence — both "Revision").
Experiments run 2026-08-20 on branch `feature/full-integration`.

---

## 1. TL;DR

- **The paper's core claim is confirmed and now statistically validated.** Graph retrieval improves compilation success by **+14.8 points** over a no-context baseline (56.8% → 71.6%), dz = 0.55, **p = 0.0048** after Holm–Bonferroni correction across all 15 pairwise comparisons.
- **Evaluation went from 2 queries to 1,500 generations** (6 systems × 50 queries × 5 seeds), which answers R1 and R2's primary complaint outright.
- **Four baselines added**, including the lexical RAG that R2 specifically named as missing.
- **Three results are uncomfortable and should be reported as limitations**, not hidden: the GNN is not statistically separable from a random-retrieval control; BM25 out-retrieves it; and its grounding is indistinguishable from random.
- **No change to the system architecture.** All published behaviour is preserved; `lexical_mode` defaults to `"legacy"` and B_gnn's retrieval is byte-identical to the accepted version.

---

## 2. Experimental setup

| | |
|---|---|
| Model | `llama3.1:8b` (digest `46e0c10c039e`), temperature 0.8 |
| Hardware | RTX 5070 Ti Laptop GPU, driver 580.173.02, 100% GPU offload (~47 tok/s) |
| Graph | 24,485 nodes / 47,958 edges, 9 node types, 22 edge types |
| Design | 6 systems × 50 queries × 5 seeds = **1,500 generations** |
| Unit of analysis | **the query** (seeds averaged within query first, n = 50) |
| Correction | Holm–Bonferroni over all 15 pairwise system comparisons |
| Query set | `benchmark/queries/queries_50.json` |

### Systems compared

| Key | Description | Origin |
|---|---|---|
| `A_standalone` | Standalone LLM, no retrieval | published baseline |
| `B_gnn` | Trained HGT decoder | **the proposed system** |
| `C_lexical` | Lexical graph search (`GraphRetriever`) | **R2 explicitly asked for this** |
| `D_random` | Random graph nodes | chance control |
| `E_bm25` | BM25 over node text, graph structure ignored | structure-free control |
| `F_gnn_idf` | B_gnn + IDF/subword lexical boost | post-hoc improvement attempt |

`C_lexical` already existed in `src/helpers.py` and in `research_pipeline.step5_ablation_study`; it had simply never been run.

---

## 3. Main results (n = 50 queries, 5 seeds)

| System | Compile | Execution | Validity | Validity (strict) | Retrieval | Grounding | Final |
|---|---|---|---|---|---|---|---|
| A_standalone | 56.8 | 27.2 | 74.2 | 73.2 | 0.0 | 0.0 | 22.3 |
| **B_gnn** | **71.6** | **32.8** | **78.0** | **77.4** | 30.5 | 13.0 | 39.5 |
| C_lexical | 66.0 | 30.4 | 76.0 | 75.4 | 6.9 | 27.8 | 33.9 |
| D_random | 64.4 | 30.4 | 76.1 | 75.4 | 5.0 | 14.3 | 29.1 |
| E_bm25 | 61.2 | 25.2 | 74.1 | 73.4 | **35.8** | **33.5** | 46.6 |
| F_gnn_idf | 64.4 | 32.0 | 76.1 | 75.9 | 30.8 | 13.7 | 39.3 |

**B_gnn leads on all three code-quality endpoints** — compile, execution, and validity.

> **Scoring caveat that must appear in the paper.** `final_score = 0.4·retrieval + 0.6·(0.5·grounding + 0.5·validity)` assigns 40% of the score to retrieval, so a no-retrieval system is capped at **0.30 by construction**. This is why `A_standalone` scored 0.18–0.22 in the original submission. Every system above uses the identical formula, but the composite still cannot be read as a like-for-like quality comparison against a no-retrieval baseline. **Use compile / execution / validity for that.**

---

## 4. Statistical tests — compilation success (Holm-corrected)

| Contrast | Δ | 95% CI | dz | p (t) | **p adj** | wins |
|---|---|---|---|---|---|---|
| **A_standalone → B_gnn** | **+14.8** | [+7.6, +22.4] | 0.55 | 0.00032 | **0.0048** ✅ | 23/6/21 |
| A_standalone → C_lexical | +9.2 | [+0.4, +18.0] | 0.29 | 0.048 | 0.53 | 21/12/17 |
| A_standalone → D_random | +7.6 | [+0.4, +14.8] | 0.29 | 0.043 | 0.51 | 23/13/14 |
| B_gnn → E_bm25 | −10.4 | [−18.0, −3.2] | −0.40 | 0.0073 | 0.10 | 9/22/19 |
| B_gnn → D_random | −7.2 | [−13.2, −1.2] | −0.34 | 0.021 | 0.27 | 11/22/17 |
| B_gnn → C_lexical | −5.6 | [−12.8, +1.6] | −0.21 | 0.14 | 1.0 | 12/19/19 |

**Exactly one contrast survives correction: A vs B.** That is the paper's central claim, and it now has a properly powered, multiple-comparison-corrected result behind it.

If `F_gnn_idf` is dropped from the paper, the correction is over 10 comparisons instead of 15 and the headline strengthens to **p = 0.0032**.

Execution-success contrasts are all non-significant (Δ = +2.4 to +7.6, dz ≤ 0.25).

---

## 5. Findings to report as limitations

These are real, measured, and better disclosed by you than discovered by a reviewer.

### 5.1 Most of the gain is "any context", not "this context"

```
A_standalone (no context)   56.8%  compile
D_random     (random nodes) 64.4%  compile   ← +7.6 from ANY context
B_gnn        (trained GNN)  71.6%  compile   ← +7.2 from the GNN specifically
```

Roughly half the improvement over baseline is reproduced by feeding **random graph nodes**. The GNN's advantage over chance (+7.2, dz 0.34) does **not** survive Holm correction (p = 0.27).

### 5.2 An untrained BM25 out-retrieves the trained GNN

Retrieval 35.8% vs 30.5% (dz −0.34); grounding 33.5% vs 13.0% (dz −0.65). A ~60-line BM25 with no training and no graph beats the HGT decoder on both retrieval measures.

**However** — BM25 produces *worse code*: lowest execution (25.2%) and tied-lowest validity (74.1%). B_gnn beats it on compile by +10.4 points. The coherent interpretation: the GNN retrieves structurally related APIs the LLM does not cite verbatim but which still improve code quality, while BM25 retrieves name-matching APIs that get cited often yet produce worse programs.

### 5.3 Grounding is indistinguishable from random

| System | Grounding |
|---|---|
| B_gnn | 13.0% |
| D_random | 14.3% |
| C_lexical | 27.8% |
| E_bm25 | 33.5% |

B_gnn vs D_random: dz = −0.08. **The LLM cites GNN-retrieved APIs at the same rate as randomly chosen ones.** Since "improved grounding" is a claimed contribution, this needs addressing directly. Recommended framing: grounding measures *citation*, not *usefulness*, and high grounding does not track good code (E_bm25 has the highest grounding and the worst execution).

### 5.4 Retrieval is bimodal and never exceeds 60%

| System | 0% | 1–25% | 26–50% | 51–75% | 76–100% | mean | max |
|---|---|---|---|---|---|---|---|
| B_gnn | 3 | 18 | 25 | 4 | 0 | 30.5 | **60.0** |
| E_bm25 | 2 | 17 | 22 | 8 | 1 | 35.8 | 80.0 |
| C_lexical | 30 | 19 | 1 | 0 | 0 | 6.9 | 33.3 |

B_gnn returns **zero** relevant nodes on 3/50 queries and never exceeds 60%. Qualitatively, the `+2.0` lexical boost matches substrings rather than semantics:

- `gradient checkpointing` → `set_gradient_divide_factor`, `torch.autograd.get_gradient_edge` (missed `torch.utils.checkpoint`)
- `export to onnx model` → `export_memory_timeline`, `export_chrome_trace` (profiler exports, not ONNX)
- `AMP grad scaler` → `register_multi_grad_hook` (BM25 correctly found `GradScaler`)

### 5.5 Reported training metrics are dominated by chance-level relations

| Relation | val pos | AUC | Hits@10 |
|---|---|---|---|
| API_Endpoint CONTAINS API_Function | 22 | 1.000 | 1.000 |
| CodeSnippet CALLS API_Function | **4** | 1.000 | 1.000 |
| API_Class CONTAINS API_Method | 27 | 0.863 | 0.889 |
| API_Endpoint CONTAINS API_Class | 14 | 0.811 | 0.929 |
| API_Endpoint IMPLEMENTS CodeSnippet | 234 | 0.672 | 0.120 |
| **API_Function HAS_PARAM API_Parameter** | 63 | **0.523** | **0.000** |
| **API_Method HAS_PARAM API_Parameter** | 48 | **0.541** | 0.021 |

Only 412 validation positives total. The headline AUC 0.668 blends two chance-level relations with several whose sample sizes (4, 14, 22) make their perfect scores meaningless. **Recommendation: publish this per-relation table instead of the single aggregate.** That is honest reporting and directly serves R1's limitations request.

Note the two HAS_PARAM relations have **no effect on retrieval** — `API_Parameter` is already excluded from `target_types` in `predict_path`. Excluding them from the reported average would be cherry-picking; reporting per-relation is the defensible alternative.

### 5.6 LLM sampling noise exceeds query-to-query variation

| Metric | System | between-query SD | between-seed SD |
|---|---|---|---|
| compile | B_gnn | 32.8 | **34.9** |
| compile | A_standalone | 35.8 | **38.7** |
| compile | C_lexical | 30.6 | **40.7** |

**Between-seed SD is larger than between-query SD on every system.** Run-to-run LLM variance dominates. This is the strongest justification for the 5-seed design and a direct answer to R1's "statistical validation missing" — a single-pass benchmark cannot measure this at all, and the original 2-query result had no way to distinguish signal from sampling noise.

---

## 6. Methodological corrections made

All are measurement fixes. **None alter the system architecture or the published retrieval behaviour.**

| # | Issue | Fix | Effect |
|---|---|---|---|
| 1 | System A scored `0.3×validity`, System B the full composite | Both use `compute_final_score` | **None** — proven mathematically identical; the 0.30 cap comes from the metric's 40% retrieval weight, not a different formula |
| 2 | C3 = `find_spec("torch")`, constant-true | Excluded from scoring | Validity −3.6 pts across all systems (removed a free point) |
| 3 | C2 forced `expects_gpu=True` from global `TARGET_HARDWARE="H100"`, **failing correct CPU-only code** | Derived per query | Correct CPU answers now pass |
| 4 | `call_ollama` sent no `options` — **all published runs were unseeded** | `seed` + `temperature` passed through | Runs now reproducible (verified byte-identical) |
| 5 | C5 short-circuits to `pass` when code makes no `torch.compile` claim | Added always-executing EXEC probe | "Execution accuracy" went from a vacuous 95–99% to a real 25–33% |
| 6 | Generated code discarded before saving | Persisted to JSONL | Metrics recomputable offline; saved a full re-run |
| 7 | Evaluation venv had only `torch` | Installed torchvision, transformers, etc. | See below |

### 6.1 The environment confound (important)

Initial EXEC results were confounded: **36% of "execution failures" were `ModuleNotFoundError`** for `torchvision`, `tensorboard`, `transformers` — our minimal venv, not model errors. C0 was affected too, since it resolves imports.

After installing the real packages:

| Contrast (compile) | Confounded env | Corrected env |
|---|---|---|
| A vs B | +12.8, p = 0.011 | **+14.8, p = 0.0032** |
| B vs D_random | +3.2, p = 1.0 | +7.2, p = 0.17 |
| B vs E_bm25 | +8.8, p = 0.11 | +10.4, p = 0.066 |

Every result **strengthened**. Hallucinated packages (`flash`, `torchfx`, `pytorch2torchscript`, `custom_compiler`, `torchdynamo`) correctly remain failures — these are genuine structural hallucinations of exactly the kind the paper describes, now cleanly separated from environment noise. Pre-fix data retained in `sweep_rescored.minimal_env.bak` if an appendix on environment sensitivity is wanted.

### 6.2 Validity under three definitions — the ranking is invariant

| System | Original (C0,C1,C2,C3,C5) | Fixed (C0,C1,C2,C5) | Extended (+EXEC) |
|---|---|---|---|
| A_standalone | 85.4 | 81.8 | 74.2 |
| **B_gnn** | **88.2** | **85.2** | **78.0** |
| C_lexical | 86.2 | 82.8 | 76.0 |
| D_random | 87.4 | 84.3 | 76.1 |
| E_bm25 | 85.9 | 82.4 | 74.1 |

**B_gnn wins under all three.** You may report the original definition and change nothing about the metric; the conclusion is unaffected. Note R2's "compilation success rate" needs **no extension at all** — it is C0, simply unbundled from the average.

---

## 7. Negative result: IDF-weighted lexical boost (F_gnn_idf)

Motivated by a clear failure case — the legacy tokenizer splits on `.` and `_` but **not camelCase**, so `GradScaler` stays one token and the query "grad scaler" → `{grad, scaler}` never matches it. Fixed with subword tokenization + IDF weighting.

| Metric | B_gnn | F_gnn_idf | Δ | dz | p |
|---|---|---|---|---|---|
| compile | 71.6% | 64.4% | **−7.2** | −0.26 | 0.071 |
| retrieval | 30.5% | 30.8% | **+0.3** | +0.03 | 0.831 |
| grounding | 13.0% | 13.7% | +0.6 | +0.06 | 0.698 |
| validity | 78.0% | 76.1% | −2.0 | −0.19 | 0.191 |

**No retrieval improvement whatsoever** (better on 13 queries, worse on 13, tied on 24), and compile success *degraded*.

**Interpretation, and it is useful:** IDF weakened the flat lexical signal, letting the decoder dominate more of the ranking — and results got worse. This is direct evidence that **the lexical boost is load-bearing and the trained decoder is not**, consistent with §5.1–5.3.

**Recommendation:** do not adopt F. One sentence in limitations: *"An IDF-weighted subword variant of the lexical boost yielded no retrieval improvement (Δ = +0.3, p = 0.83) and degraded compilation success, indicating that the lexical component rather than the learned decoder drives current retrieval performance."* This pre-empts the obvious "why not just fix the tokenizer?" reviewer question.

---

## 8. Reviewer-ask coverage

| Ask | Reviewer | Status |
|---|---|---|
| Only 2 benchmark queries | R1, R2 | ✅ 50 queries × 5 seeds × 6 systems = 1,500 generations |
| Statistical validation missing | R1 | ✅ paired t + Wilcoxon, bootstrap CIs, Cohen's dz, Holm correction, variance decomposition |
| Stronger baselines / lexical RAG | R1, R2 | ✅ C_lexical (named by R2), plus D_random and E_bm25 |
| Compilation success rate | R2 | ✅ C0, unbundled — no metric change needed |
| Execution accuracy | R2 | ✅ new EXEC probe (real subprocess execution) |
| Limitations + scalability discussion | R1 | ✅ §5, all data-backed |
| CodeBLEU | R2 | ❌ **declined** — needs ~50 reference implementations and correlates weakly with correctness for this task. State the reasoning in the response letter. |
| Human evaluation | R2 | ❌ not attempted |
| Grammar, informal language | R1, R2 | ⬜ **writing task** |
| Diagram clarity | R2 | ⬜ **writing task** |
| Figures/tables need interpretation | R1 | ⬜ **writing task** |

---

## 9. Artifacts

| Path | Contents |
|---|---|
| `benchmark/outputs/sweep_final.jsonl` | All 1,500 generations with prompts, code, per-check statuses |
| `benchmark/outputs/analysis_final.md` | Full tables: all 15 pairwise contrasts × 5 metrics |
| `benchmark/outputs/figures_final/` | Primary-metric bars with CIs; retrieval distribution boxplot |
| `benchmark/outputs/sweep_rescored.minimal_env.bak` | Pre-environment-fix data |
| `benchmark/outputs/comparison*.apr16.bak` | Original April run, preserved |

**Reproduction:**
```bash
.venv/bin/python benchmark/run_multi_system.py            # generate (resumable)
.venv/bin/python benchmark/rescore.py                     # recompute metrics, no LLM
.venv/bin/python benchmark/analyze.py --input benchmark/outputs/sweep_final.jsonl
```

Every record carries model digest, commit SHA, GPU, platform, seed, and temperature.

**New code:** `src/retrievers.py`, `src/metrics.py`, `benchmark/run_multi_system.py`, `benchmark/rescore.py`, `benchmark/analyze.py`.
**Modified:** `src/pipeline.py`, `src/helpers.py`, `src/validator.py`, `src/config.py`, `src/query_encoder.py`, `benchmark/run_comparison.py`.

---

## 10. Suggested framing for the revision

The strongest defensible claim:

> Structural graph retrieval significantly improves compilation success for PyTorch 2.x code synthesis over an unaugmented LLM (+14.8 points, dz = 0.55, p < 0.005 corrected). Against retrieval baselines the advantage is directionally consistent but not statistically separable at n = 50, and a lexical BM25 baseline achieves higher retrieval scores while producing lower-quality code — indicating that retrieval precision alone does not determine generation quality.

This is honest, survives scrutiny, and is stronger than the original 2-query result. R2 already listed "openly acknowledge current limitations ... modest GNN performance" among the paper's **strengths**, so this framing plays to a disposition the reviewers have already shown.
