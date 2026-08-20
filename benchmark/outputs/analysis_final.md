# Multi-System Benchmark Analysis

- **Model**: `llama3.1:8b` (digest `46e0c10c039e`), temperature 0.8
- **Commit**: `f1794d1f13f0` (dirty tree)
- **GPU**: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 580.173.02
- **Design**: 6 systems x 50 queries x 5 seeds = 1500 generations
- **Unit of analysis**: the query (seeds averaged within query first, n=50)

## Systems

| Key | Description |
|---|---|
| `A_standalone` | Standalone LLM, no retrieval (baseline) |
| `B_gnn` | Trained HGT decoder (proposed) |
| `C_lexical` | Lexical graph search (existing GraphRetriever) |
| `D_random` | Random nodes (chance control) |
| `E_bm25` | BM25 over node text, no graph structure |

## Primary results

Compilation and execution rates are the primary endpoints; the composite `final_score` is secondary and retrieval-weighted (see caveat below). All values are percentages.

| System | Compile | Execution | Validity | Validity (strict) | Retrieval | Grounding | Final | Final (strict) |
|---|---|---|---|---|---|---|---|---|
| A_standalone | 56.8 | 27.2 | 74.2 | 73.2 | 0.0 | 0.0 | 22.3 | 22.0 |
| B_gnn | 71.6 | 32.8 | 78.0 | 77.4 | 30.5 | 13.0 | 39.5 | 39.3 |
| C_lexical | 66.0 | 30.4 | 76.0 | 75.4 | 6.9 | 27.8 | 33.9 | 33.7 |
| D_random | 64.4 | 30.4 | 76.1 | 75.4 | 5.0 | 14.3 | 29.1 | 28.9 |
| E_bm25 | 61.2 | 25.2 | 74.1 | 73.4 | 35.8 | 33.5 | 46.6 | 46.4 |
| F_gnn_idf | 64.4 | 32.0 | 76.1 | 75.9 | 30.8 | 13.7 | 39.3 | 39.2 |

> **Scoring caveat.** `final_score = 0.4*retrieval + 0.6*(0.5*grounding + 0.5*validity)` assigns 40% of the score to retrieval, so any system that retrieves nothing (`A_standalone`) is capped at 0.30 by construction. Every system here is scored with this identical formula, but the composite still cannot be read as a like-for-like quality comparison against a no-retrieval baseline. Use compile/execution/validity for that.

## Pairwise comparisons (Holm-Bonferroni corrected)

### `compile_success`

| A | B | mean A | mean B | Δ (B−A) | 95% CI | dz | p (t) | p adj | p (Wilcoxon) | p adj | wins B/A/tie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_standalone | B_gnn | 56.8 | 71.6 | **+14.8** | [+7.6, +22.4] | 0.55 | 0.00032 | 0.0048 | 0.0021 | 0.031 | 23/6/21 |
| A_standalone | C_lexical | 56.8 | 66.0 | +9.2 | [+0.4, +18.0] | 0.29 | 0.048 | 0.53 | 0.051 | 0.66 | 21/12/17 |
| A_standalone | D_random | 56.8 | 64.4 | +7.6 | [+0.4, +14.8] | 0.29 | 0.043 | 0.51 | 0.065 | 0.72 | 23/13/14 |
| A_standalone | E_bm25 | 56.8 | 61.2 | +4.4 | [-4.8, +13.6] | 0.13 | 0.36 | 1 | 0.54 | 1 | 19/15/16 |
| A_standalone | F_gnn_idf | 56.8 | 64.4 | +7.6 | [-0.4, +15.6] | 0.26 | 0.074 | 0.71 | 0.066 | 0.72 | 20/13/17 |
| B_gnn | C_lexical | 71.6 | 66.0 | -5.6 | [-12.8, +1.6] | -0.21 | 0.14 | 1 | 0.31 | 1 | 12/19/19 |
| B_gnn | D_random | 71.6 | 64.4 | -7.2 | [-13.2, -1.2] | -0.34 | 0.021 | 0.27 | 0.054 | 0.66 | 11/22/17 |
| B_gnn | E_bm25 | 71.6 | 61.2 | -10.4 | [-18.0, -3.2] | -0.40 | 0.0073 | 0.1 | 0.015 | 0.2 | 9/22/19 |
| B_gnn | F_gnn_idf | 71.6 | 64.4 | -7.2 | [-14.8, +0.4] | -0.26 | 0.071 | 0.71 | 0.23 | 1 | 9/19/22 |
| C_lexical | D_random | 66.0 | 64.4 | -1.6 | [-8.4, +5.2] | -0.06 | 0.65 | 1 | 0.31 | 1 | 13/19/18 |
| C_lexical | E_bm25 | 66.0 | 61.2 | -4.8 | [-14.0, +4.0] | -0.15 | 0.3 | 1 | 0.22 | 1 | 14/20/16 |
| C_lexical | F_gnn_idf | 66.0 | 64.4 | -1.6 | [-10.8, +7.2] | -0.05 | 0.73 | 1 | 0.92 | 1 | 19/18/13 |
| D_random | E_bm25 | 64.4 | 61.2 | -3.2 | [-10.4, +3.6] | -0.13 | 0.38 | 1 | 0.45 | 1 | 14/15/21 |
| D_random | F_gnn_idf | 64.4 | 64.4 | +0.0 | [-6.4, +6.4] | 0.00 | 1 | 1 | 0.69 | 1 | 16/14/20 |
| E_bm25 | F_gnn_idf | 61.2 | 64.4 | +3.2 | [-3.6, +10.0] | 0.13 | 0.38 | 1 | 0.22 | 1 | 18/14/18 |

### `execution_success`

| A | B | mean A | mean B | Δ (B−A) | 95% CI | dz | p (t) | p adj | p (Wilcoxon) | p adj | wins B/A/tie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_standalone | B_gnn | 27.2 | 32.8 | +5.6 | [-0.8, +12.8] | 0.22 | 0.12 | 1 | 0.22 | 1 | 17/8/25 |
| A_standalone | C_lexical | 27.2 | 30.4 | +3.2 | [-3.6, +10.0] | 0.13 | 0.36 | 1 | 0.35 | 1 | 15/13/22 |
| A_standalone | D_random | 27.2 | 30.4 | +3.2 | [-3.2, +10.0] | 0.13 | 0.36 | 1 | 0.37 | 1 | 13/10/27 |
| A_standalone | E_bm25 | 27.2 | 25.2 | -2.0 | [-9.2, +5.6] | -0.08 | 0.59 | 1 | 0.43 | 1 | 11/15/24 |
| A_standalone | F_gnn_idf | 27.2 | 32.0 | +4.8 | [-1.2, +10.8] | 0.22 | 0.13 | 1 | 0.23 | 1 | 17/9/24 |
| B_gnn | C_lexical | 32.8 | 30.4 | -2.4 | [-10.8, +5.6] | -0.08 | 0.58 | 1 | 0.84 | 1 | 13/14/23 |
| B_gnn | D_random | 32.8 | 30.4 | -2.4 | [-10.8, +5.6] | -0.08 | 0.57 | 1 | 0.82 | 1 | 14/14/22 |
| B_gnn | E_bm25 | 32.8 | 25.2 | -7.6 | [-16.0, +0.4] | -0.25 | 0.081 | 1 | 0.078 | 1 | 10/17/23 |
| B_gnn | F_gnn_idf | 32.8 | 32.0 | -0.8 | [-8.4, +6.4] | -0.03 | 0.84 | 1 | 0.85 | 1 | 16/13/21 |
| C_lexical | D_random | 30.4 | 30.4 | +0.0 | [-6.4, +6.4] | 0.00 | 1 | 1 | 0.9 | 1 | 13/9/28 |
| C_lexical | E_bm25 | 30.4 | 25.2 | -5.2 | [-11.2, +0.4] | -0.25 | 0.079 | 1 | 0.069 | 0.97 | 10/14/26 |
| C_lexical | F_gnn_idf | 30.4 | 32.0 | +1.6 | [-5.6, +8.4] | 0.06 | 0.66 | 1 | 0.47 | 1 | 16/11/23 |
| D_random | E_bm25 | 30.4 | 25.2 | -5.2 | [-12.0, +1.2] | -0.22 | 0.13 | 1 | 0.11 | 1 | 9/17/24 |
| D_random | F_gnn_idf | 30.4 | 32.0 | +1.6 | [-5.2, +8.0] | 0.07 | 0.64 | 1 | 0.78 | 1 | 16/13/21 |
| E_bm25 | F_gnn_idf | 25.2 | 32.0 | +6.8 | [-0.4, +14.0] | 0.26 | 0.074 | 1 | 0.06 | 0.91 | 18/6/26 |

### `validity`

| A | B | mean A | mean B | Δ (B−A) | 95% CI | dz | p (t) | p adj | p (Wilcoxon) | p adj | wins B/A/tie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_standalone | B_gnn | 74.2 | 78.0 | +3.8 | [+1.4, +6.5] | 0.41 | 0.0057 | 0.085 | 0.0078 | 0.11 | 27/15/8 |
| A_standalone | C_lexical | 74.2 | 76.0 | +1.8 | [-1.3, +5.0] | 0.16 | 0.27 | 1 | 0.4 | 1 | 24/21/5 |
| A_standalone | D_random | 74.2 | 76.1 | +1.9 | [-0.6, +4.4] | 0.21 | 0.14 | 1 | 0.32 | 1 | 25/19/6 |
| A_standalone | E_bm25 | 74.2 | 74.1 | -0.1 | [-3.0, +2.8] | -0.01 | 0.94 | 1 | 0.88 | 1 | 22/21/7 |
| A_standalone | F_gnn_idf | 74.2 | 76.1 | +1.9 | [-0.5, +4.3] | 0.21 | 0.14 | 1 | 0.13 | 1 | 27/19/4 |
| B_gnn | C_lexical | 78.0 | 76.0 | -2.0 | [-4.9, +0.8] | -0.19 | 0.17 | 1 | 0.16 | 1 | 20/24/6 |
| B_gnn | D_random | 78.0 | 76.1 | -1.9 | [-4.4, +0.5] | -0.21 | 0.14 | 1 | 0.13 | 1 | 20/23/7 |
| B_gnn | E_bm25 | 78.0 | 74.1 | -4.0 | [-6.7, -1.2] | -0.40 | 0.0066 | 0.092 | 0.0052 | 0.078 | 15/26/9 |
| B_gnn | F_gnn_idf | 78.0 | 76.1 | -2.0 | [-4.8, +0.9] | -0.19 | 0.19 | 1 | 0.19 | 1 | 18/25/7 |
| C_lexical | D_random | 76.0 | 76.1 | +0.1 | [-1.8, +2.2] | 0.02 | 0.91 | 1 | 0.82 | 1 | 18/20/12 |
| C_lexical | E_bm25 | 76.0 | 74.1 | -1.9 | [-4.5, +0.6] | -0.21 | 0.14 | 1 | 0.16 | 1 | 18/24/8 |
| C_lexical | F_gnn_idf | 76.0 | 76.1 | +0.1 | [-2.9, +3.0] | 0.01 | 0.96 | 1 | 0.85 | 1 | 24/22/4 |
| D_random | E_bm25 | 76.1 | 74.1 | -2.0 | [-4.5, +0.3] | -0.23 | 0.11 | 1 | 0.11 | 1 | 18/24/8 |
| D_random | F_gnn_idf | 76.1 | 76.1 | -0.0 | [-2.3, +2.2] | -0.00 | 0.97 | 1 | 0.8 | 1 | 23/19/8 |
| E_bm25 | F_gnn_idf | 74.1 | 76.1 | +2.0 | [-0.5, +4.5] | 0.22 | 0.12 | 1 | 0.14 | 1 | 26/17/7 |

### `validity_strict`

| A | B | mean A | mean B | Δ (B−A) | 95% CI | dz | p (t) | p adj | p (Wilcoxon) | p adj | wins B/A/tie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_standalone | B_gnn | 73.2 | 77.4 | **+4.2** | [+1.8, +6.9] | 0.45 | 0.0025 | 0.037 | 0.0032 | 0.048 | 27/12/11 |
| A_standalone | C_lexical | 73.2 | 75.4 | +2.2 | [-1.0, +5.4] | 0.19 | 0.2 | 1 | 0.34 | 1 | 24/20/6 |
| A_standalone | D_random | 73.2 | 75.4 | +2.2 | [-0.2, +4.8] | 0.25 | 0.086 | 0.95 | 0.19 | 1 | 23/19/8 |
| A_standalone | E_bm25 | 73.2 | 73.4 | +0.2 | [-2.8, +3.1] | 0.01 | 0.92 | 1 | 0.96 | 1 | 20/21/9 |
| A_standalone | F_gnn_idf | 73.2 | 75.9 | +2.7 | [+0.2, +5.2] | 0.30 | 0.038 | 0.49 | 0.036 | 0.47 | 28/17/5 |
| B_gnn | C_lexical | 77.4 | 75.4 | -2.1 | [-5.0, +0.9] | -0.20 | 0.17 | 1 | 0.11 | 1 | 19/23/8 |
| B_gnn | D_random | 77.4 | 75.4 | -2.0 | [-4.5, +0.4] | -0.22 | 0.12 | 1 | 0.095 | 1 | 16/23/11 |
| B_gnn | E_bm25 | 77.4 | 73.4 | -4.1 | [-6.9, -1.3] | -0.41 | 0.0053 | 0.074 | 0.0044 | 0.061 | 12/26/12 |
| B_gnn | F_gnn_idf | 77.4 | 75.9 | -1.5 | [-4.5, +1.4] | -0.14 | 0.32 | 1 | 0.31 | 1 | 20/22/8 |
| C_lexical | D_random | 75.4 | 75.4 | +0.1 | [-1.9, +2.2] | 0.01 | 0.94 | 1 | 0.83 | 1 | 17/20/13 |
| C_lexical | E_bm25 | 75.4 | 73.4 | -2.0 | [-4.6, +0.6] | -0.21 | 0.14 | 1 | 0.17 | 1 | 17/24/9 |
| C_lexical | F_gnn_idf | 75.4 | 75.9 | +0.6 | [-2.5, +3.6] | 0.05 | 0.72 | 1 | 0.62 | 1 | 24/20/6 |
| D_random | E_bm25 | 75.4 | 73.4 | -2.1 | [-4.6, +0.3] | -0.23 | 0.11 | 1 | 0.11 | 1 | 16/23/11 |
| D_random | F_gnn_idf | 75.4 | 75.9 | +0.5 | [-1.9, +2.9] | 0.05 | 0.7 | 1 | 0.62 | 1 | 24/17/9 |
| E_bm25 | F_gnn_idf | 73.4 | 75.9 | +2.6 | [-0.0, +5.1] | 0.27 | 0.059 | 0.71 | 0.054 | 0.65 | 27/14/9 |

### `final_score`

| A | B | mean A | mean B | Δ (B−A) | 95% CI | dz | p (t) | p adj | p (Wilcoxon) | p adj | wins B/A/tie |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_standalone | B_gnn | 22.3 | 39.5 | **+17.3** | [+15.0, +19.6] | 2.02 | 4e-19 | 5.6e-18 | 1.8e-15 | 2.7e-14 | 50/0/0 |
| A_standalone | C_lexical | 22.3 | 33.9 | **+11.6** | [+9.5, +13.9] | 1.44 | 1.1e-13 | 1.2e-12 | 1.7e-09 | 1.7e-08 | 47/1/2 |
| A_standalone | D_random | 22.3 | 29.1 | **+6.9** | [+5.9, +7.9] | 1.93 | 2.5e-18 | 3.2e-17 | 8e-10 | 9.8e-09 | 49/1/0 |
| A_standalone | E_bm25 | 22.3 | 46.6 | **+24.3** | [+20.7, +28.1] | 1.78 | 5.5e-17 | 6.7e-16 | 1.1e-09 | 1.2e-08 | 49/0/1 |
| A_standalone | F_gnn_idf | 22.3 | 39.3 | **+17.0** | [+14.8, +19.1] | 2.11 | 8e-20 | 1.2e-18 | 7.6e-10 | 9.8e-09 | 50/0/0 |
| B_gnn | C_lexical | 39.5 | 33.9 | **-5.6** | [-8.2, -3.0] | -0.58 | 0.00014 | 0.00036 | 0.00016 | 0.00047 | 11/39/0 |
| B_gnn | D_random | 39.5 | 29.1 | **-10.4** | [-12.7, -8.2] | -1.24 | 1.2e-11 | 9.8e-11 | 4.5e-09 | 3.8e-08 | 5/45/0 |
| B_gnn | E_bm25 | 39.5 | 46.6 | **+7.1** | [+4.0, +10.2] | 0.63 | 5.2e-05 | 0.00021 | 0.00022 | 0.00047 | 36/14/0 |
| B_gnn | F_gnn_idf | 39.5 | 39.3 | -0.3 | [-2.2, +1.6] | -0.04 | 0.8 | 0.8 | 0.84 | 0.84 | 22/25/3 |
| C_lexical | D_random | 33.9 | 29.1 | **-4.8** | [-6.8, -2.8] | -0.65 | 3.1e-05 | 0.00016 | 8.9e-05 | 0.00044 | 15/35/0 |
| C_lexical | E_bm25 | 33.9 | 46.6 | **+12.7** | [+9.2, +16.2] | 0.98 | 9e-09 | 6.3e-08 | 2.2e-08 | 1.6e-07 | 41/9/0 |
| C_lexical | F_gnn_idf | 33.9 | 39.3 | **+5.4** | [+2.8, +7.8] | 0.59 | 0.00012 | 0.00036 | 8.9e-05 | 0.00044 | 39/11/0 |
| D_random | E_bm25 | 29.1 | 46.6 | **+17.5** | [+13.9, +21.0] | 1.32 | 1.8e-12 | 1.6e-11 | 4.3e-09 | 3.8e-08 | 45/4/1 |
| D_random | F_gnn_idf | 29.1 | 39.3 | **+10.1** | [+8.2, +12.0] | 1.41 | 2.2e-13 | 2.2e-12 | 1.4e-12 | 1.9e-11 | 46/4/0 |
| E_bm25 | F_gnn_idf | 46.6 | 39.3 | **-7.3** | [-10.3, -4.5] | -0.70 | 8.7e-06 | 5.2e-05 | 5e-05 | 0.0003 | 14/35/1 |

## Headline contrasts

The comparisons that actually test the paper's claim:

| Contrast | Question | Metric | Δ | dz | p adj |
|---|---|---|---|---|---|
| A_standalone vs B_gnn | Does retrieval help at all? | `compile_success` | +14.8 | 0.55 | 0.0048 |
| C_lexical vs B_gnn | Does the GNN beat lexical search? | `compile_success` | +5.6 | 0.21 | 1 |
| D_random vs B_gnn | Does the GNN beat chance? | `compile_success` | +7.2 | 0.34 | 0.27 |
| E_bm25 vs B_gnn | Does the GNN beat BM25 (no graph)? | `compile_success` | +10.4 | 0.40 | 0.1 |
| A_standalone vs B_gnn | Does retrieval help at all? | `execution_success` | +5.6 | 0.22 | 1 |
| C_lexical vs B_gnn | Does the GNN beat lexical search? | `execution_success` | +2.4 | 0.08 | 1 |
| D_random vs B_gnn | Does the GNN beat chance? | `execution_success` | +2.4 | 0.08 | 1 |
| E_bm25 vs B_gnn | Does the GNN beat BM25 (no graph)? | `execution_success` | +7.6 | 0.25 | 1 |
| A_standalone vs B_gnn | Does retrieval help at all? | `validity` | +3.8 | 0.41 | 0.085 |
| C_lexical vs B_gnn | Does the GNN beat lexical search? | `validity` | +2.0 | 0.19 | 1 |
| D_random vs B_gnn | Does the GNN beat chance? | `validity` | +1.9 | 0.21 | 1 |
| E_bm25 vs B_gnn | Does the GNN beat BM25 (no graph)? | `validity` | +4.0 | 0.40 | 0.092 |

## Variance decomposition

`between_seed_sd` is the LLM sampling noise at fixed query and system — the quantity a single-pass benchmark cannot measure.

| Metric | System | between-query SD | between-seed SD |
|---|---|---|---|
| `compile_success` | A_standalone | 35.8 | 38.7 |
| `compile_success` | B_gnn | 32.8 | 34.9 |
| `compile_success` | C_lexical | 30.6 | 40.7 |
| `compile_success` | D_random | 32.1 | 40.0 |
| `compile_success` | E_bm25 | 36.5 | 36.6 |
| `compile_success` | F_gnn_idf | 30.8 | 41.2 |
| `execution_success` | A_standalone | 30.7 | 36.3 |
| `execution_success` | B_gnn | 33.7 | 36.9 |
| `execution_success` | C_lexical | 30.8 | 38.5 |
| `execution_success` | D_random | 30.0 | 39.2 |
| `execution_success` | E_bm25 | 28.8 | 36.6 |
| `execution_success` | F_gnn_idf | 31.8 | 38.5 |
| `validity` | A_standalone | 13.4 | 13.6 |
| `validity` | B_gnn | 13.8 | 13.0 |
| `validity` | C_lexical | 12.5 | 14.5 |
| `validity` | D_random | 11.4 | 14.0 |
| `validity` | E_bm25 | 13.0 | 11.9 |
| `validity` | F_gnn_idf | 12.6 | 14.0 |
| `validity_strict` | A_standalone | 13.6 | 14.0 |
| `validity_strict` | B_gnn | 13.9 | 13.1 |
| `validity_strict` | C_lexical | 12.8 | 14.5 |
| `validity_strict` | D_random | 11.8 | 14.0 |
| `validity_strict` | E_bm25 | 13.2 | 11.8 |
| `validity_strict` | F_gnn_idf | 12.7 | 14.1 |

## Retrieval quality distribution

| System | 0% | 1-25% | 26-50% | 51-75% | 76-100% | mean | max |
|---|---|---|---|---|---|---|---|
| A_standalone | 50 | 0 | 0 | 0 | 0 | 0.0 | 0.0 |
| B_gnn | 3 | 18 | 25 | 4 | 0 | 30.5 | 60.0 |
| C_lexical | 30 | 19 | 1 | 0 | 0 | 6.9 | 33.3 |
| D_random | 18 | 32 | 0 | 0 | 0 | 5.0 | 20.0 |
| E_bm25 | 2 | 17 | 22 | 8 | 1 | 35.8 | 80.0 |
| F_gnn_idf | 2 | 19 | 25 | 4 | 0 | 30.8 | 62.5 |

## Validator health

Skip rates must be published: a skipped check earns half credit in `validity`, so a high skip rate inflates it. `validity_strict` counts skips as failures.

`graph_break_safe` is the old C5 check. It auto-passes any code that makes no `torch.compile` claim, so it is near-100% for every system and is **not** an execution metric — `execution_success` (the EXEC probe, which always runs the code) is. They are reported separately so the distinction is auditable.

| System | EXEC timeout | C5 skip | graph_break_safe | no extractable code |
|---|---|---|---|---|
| A_standalone | 10.0 | 0.0 | 97.6 | 0.0 |
| B_gnn | 6.0 | 0.0 | 98.8 | 0.0 |
| C_lexical | 6.4 | 0.0 | 97.2 | 0.0 |
| D_random | 6.8 | 0.0 | 98.0 | 0.0 |
| E_bm25 | 7.2 | 0.0 | 95.2 | 0.0 |
| F_gnn_idf | 1.6 | 0.0 | 98.4 | 0.0 |
