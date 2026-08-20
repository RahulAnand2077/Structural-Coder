"""
analyze.py — Statistics and tables for the multi-system sweep
==============================================================
Reads benchmark/outputs/sweep.jsonl and produces the numbers the paper's
results section needs.

    python benchmark/analyze.py
    python benchmark/analyze.py --input benchmark/outputs/sweep.jsonl

Method notes (these matter for the write-up):

* **Unit of analysis is the query, not the generation.** The 5 seeds per query
  are averaged first, then paired tests run across the 50 query means. Treating
  250 generations as independent would inflate n fivefold and understate the
  p-values, since generations of the same query are correlated.
* **Seed variance is reported separately** as the LLM sampling-noise estimate,
  which is what "statistical validation" was missing.
* **Holm-Bonferroni across the 10 pairwise system comparisons.** With 5 systems
  an uncorrected sweep would almost certainly manufacture a false positive.
* Both a parametric (paired t) and a non-parametric (Wilcoxon signed-rank) test
  are reported, because bounded 0-1 scores are not normal.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import ALL_METRICS, PRIMARY_METRICS, SECONDARY_METRICS  # noqa: E402

BOOTSTRAP_N = 10_000


# ─────────────────────────────────────────────────────────────────────
#  Loading / aggregation
# ─────────────────────────────────────────────────────────────────────

def load(path: Path) -> tuple[list[dict], dict]:
    records, header = [], {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("_type") == "run_header":
                header = rec
            else:
                records.append(rec)
    return records, header


def by_query(records: list[dict], metric: str) -> dict[str, dict[str, float]]:
    """{system: {query: mean over seeds}} — collapses seeds first."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if metric in r:
            acc[r["system"]][r["query"]].append(float(r[metric]))
    return {sysname: {q: st.mean(v) for q, v in qs.items()} for sysname, qs in acc.items()}


# ─────────────────────────────────────────────────────────────────────
#  Statistics
# ─────────────────────────────────────────────────────────────────────

def bootstrap_ci(diffs: np.ndarray, n: int = BOOTSTRAP_N, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the paired mean difference."""
    if len(diffs) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(12345)  # fixed: the reported CI must be reproducible
    idx = rng.integers(0, len(diffs), size=(n, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def paired_compare(a: dict[str, float], b: dict[str, float]) -> dict:
    """Compare system A vs B over the queries they share."""
    shared = sorted(set(a) & set(b))
    x = np.array([a[q] for q in shared])
    y = np.array([b[q] for q in shared])
    d = y - x  # positive => b better

    out = {
        "n": len(shared),
        "mean_a": float(x.mean()) if len(x) else float("nan"),
        "mean_b": float(y.mean()) if len(y) else float("nan"),
        "mean_diff": float(d.mean()) if len(d) else float("nan"),
        "wins_b": int((d > 0).sum()),
        "wins_a": int((d < 0).sum()),
        "ties": int((d == 0).sum()),
    }

    if len(d) < 2 or np.allclose(d, 0):
        # A perfectly tied comparison is a real outcome, not an error.
        out.update(t=float("nan"), p_t=1.0, dz=0.0, p_wilcoxon=1.0,
                   ci_low=0.0, ci_high=0.0)
        return out

    t, p_t = stats.ttest_rel(y, x)
    sd = d.std(ddof=1)
    try:
        _, p_w = stats.wilcoxon(y, x, zero_method="wilcox")
    except ValueError:
        p_w = 1.0
    lo, hi = bootstrap_ci(d)
    out.update(
        t=float(t), p_t=float(p_t),
        dz=float(d.mean() / sd) if sd > 0 else 0.0,
        p_wilcoxon=float(p_w), ci_low=lo, ci_high=hi,
    )
    return out


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)          # enforce monotonicity
        adj[i] = min(1.0, running)
    return adj


def seed_variance(records: list[dict], metric: str) -> dict[str, dict]:
    """Split total variance into between-query and between-seed (LLM noise)."""
    acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if metric in r:
            acc[r["system"]][r["query"]].append(float(r[metric]))
    out = {}
    for sysname, qs in acc.items():
        qmeans = [st.mean(v) for v in qs.values()]
        within = [st.variance(v) for v in qs.values() if len(v) > 1]
        out[sysname] = {
            "between_query_sd": st.stdev(qmeans) if len(qmeans) > 1 else 0.0,
            "between_seed_sd": math.sqrt(st.mean(within)) if within else 0.0,
            "n_queries": len(qs),
            "seeds_per_query": st.mean([len(v) for v in qs.values()]) if qs else 0,
        }
    return out


# ─────────────────────────────────────────────────────────────────────
#  Reporting
# ─────────────────────────────────────────────────────────────────────

def pct(x: float) -> str:
    return "n/a" if x != x else f"{x*100:.1f}"


def summary_table(records: list[dict], systems: list[str]) -> list[str]:
    lines = [
        "| System | Compile | Execution | Validity | Validity (strict) | Retrieval | Grounding | Final | Final (strict) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in systems:
        cells = []
        for m in ("compile_success", "execution_success", "validity", "validity_strict",
                  "retrieval", "grounding", "final_score", "final_score_strict"):
            qm = by_query(records, m).get(s, {})
            vals = list(qm.values())
            cells.append(f"{pct(st.mean(vals))}" if vals else "n/a")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="benchmark/outputs/sweep.jsonl")
    ap.add_argument("--output", default="benchmark/outputs/analysis.md")
    ap.add_argument("--figures", default="benchmark/outputs/figures")
    ap.add_argument("--baseline", default="B_gnn", help="system all others are compared against")
    args = ap.parse_args()

    path = Path(args.input)
    records, header = load(path)
    if not records:
        raise SystemExit(f"No records in {path}")

    systems = sorted({r["system"] for r in records})
    queries = sorted({r["query"] for r in records})
    seeds = sorted({r["seed"] for r in records})

    out: list[str] = []
    w = out.append

    w("# Multi-System Benchmark Analysis\n")
    w(f"- **Model**: `{header.get('model','?')}` (digest `{header.get('model_digest','?')}`), "
      f"temperature {header.get('temperature','?')}")
    w(f"- **Commit**: `{header.get('commit','?')[:12]}`"
      f"{' (dirty tree)' if header.get('git_dirty') else ''}")
    w(f"- **GPU**: {header.get('gpu','?')}")
    w(f"- **Design**: {len(systems)} systems x {len(queries)} queries x {len(seeds)} seeds "
      f"= {len(records)} generations")
    w(f"- **Unit of analysis**: the query (seeds averaged within query first, n={len(queries)})\n")

    w("## Systems\n")
    w("| Key | Description |")
    w("|---|---|")
    for s, desc in [
        ("A_standalone", "Standalone LLM, no retrieval (baseline)"),
        ("B_gnn", "Trained HGT decoder (proposed)"),
        ("C_lexical", "Lexical graph search (existing GraphRetriever)"),
        ("D_random", "Random nodes (chance control)"),
        ("E_bm25", "BM25 over node text, no graph structure"),
    ]:
        if s in systems:
            w(f"| `{s}` | {desc} |")
    w("")

    w("## Primary results\n")
    w("Compilation and execution rates are the primary endpoints; the composite "
      "`final_score` is secondary and retrieval-weighted (see caveat below). All "
      "values are percentages.\n")
    out.extend(summary_table(records, systems))
    w("")
    w("> **Scoring caveat.** `final_score = 0.4*retrieval + 0.6*(0.5*grounding + 0.5*validity)` "
      "assigns 40% of the score to retrieval, so any system that retrieves nothing "
      "(`A_standalone`) is capped at 0.30 by construction. Every system here is scored "
      "with this identical formula, but the composite still cannot be read as a like-for-like "
      "quality comparison against a no-retrieval baseline. Use compile/execution/validity for that.\n")

    # ── pairwise, Holm-corrected ─────────────────────────────────────
    w("## Pairwise comparisons (Holm-Bonferroni corrected)\n")
    for metric in PRIMARY_METRICS + ("final_score",):
        qm = by_query(records, metric)
        pairs = list(combinations(systems, 2))
        results = [paired_compare(qm.get(a, {}), qm.get(b, {})) for a, b in pairs]
        adj_t = holm([r["p_t"] for r in results])
        adj_w = holm([r["p_wilcoxon"] for r in results])

        w(f"### `{metric}`\n")
        w("| A | B | mean A | mean B | Δ (B−A) | 95% CI | dz | p (t) | p adj | p (Wilcoxon) | p adj | wins B/A/tie |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (a, b), r, pa, pw in zip(pairs, results, adj_t, adj_w):
            sig = "**" if pa < 0.05 else ""
            w(f"| {a} | {b} | {pct(r['mean_a'])} | {pct(r['mean_b'])} | "
              f"{sig}{r['mean_diff']*100:+.1f}{sig} | "
              f"[{r['ci_low']*100:+.1f}, {r['ci_high']*100:+.1f}] | {r['dz']:.2f} | "
              f"{r['p_t']:.2g} | {pa:.2g} | {r['p_wilcoxon']:.2g} | {pw:.2g} | "
              f"{r['wins_b']}/{r['wins_a']}/{r['ties']} |")
        w("")

    # ── headline contrasts ───────────────────────────────────────────
    w("## Headline contrasts\n")
    w("The comparisons that actually test the paper's claim:\n")
    w("| Contrast | Question | Metric | Δ | dz | p adj |")
    w("|---|---|---|---|---|---|")
    contrasts = [
        ("A_standalone", "B_gnn", "Does retrieval help at all?"),
        ("C_lexical", "B_gnn", "Does the GNN beat lexical search?"),
        ("D_random", "B_gnn", "Does the GNN beat chance?"),
        ("E_bm25", "B_gnn", "Does the GNN beat BM25 (no graph)?"),
    ]
    for metric in ("compile_success", "execution_success", "validity"):
        qm = by_query(records, metric)
        pairs = list(combinations(systems, 2))
        allp = holm([paired_compare(qm.get(a, {}), qm.get(b, {}))["p_t"] for a, b in pairs])
        lookup = {frozenset(p): adj for p, adj in zip(pairs, allp)}
        for a, b, question in contrasts:
            if a not in systems or b not in systems:
                continue
            r = paired_compare(qm.get(a, {}), qm.get(b, {}))
            adj = lookup.get(frozenset((a, b)), float("nan"))
            w(f"| {a} vs {b} | {question} | `{metric}` | {r['mean_diff']*100:+.1f} | "
              f"{r['dz']:.2f} | {adj:.2g} |")
    w("")

    # ── variance ─────────────────────────────────────────────────────
    w("## Variance decomposition\n")
    w("`between_seed_sd` is the LLM sampling noise at fixed query and system — the "
      "quantity a single-pass benchmark cannot measure.\n")
    w("| Metric | System | between-query SD | between-seed SD |")
    w("|---|---|---|---|")
    for metric in PRIMARY_METRICS:
        for s, v in sorted(seed_variance(records, metric).items()):
            w(f"| `{metric}` | {s} | {pct(v['between_query_sd'])} | {pct(v['between_seed_sd'])} |")
    w("")

    # ── retrieval distribution ───────────────────────────────────────
    w("## Retrieval quality distribution\n")
    w("| System | 0% | 1-25% | 26-50% | 51-75% | 76-100% | mean | max |")
    w("|---|---|---|---|---|---|---|---|")
    for s in systems:
        vals = list(by_query(records, "retrieval").get(s, {}).values())
        if not vals:
            continue
        bins = [0] * 5
        for v in vals:
            p = v * 100
            bins[0 if p == 0 else 1 if p <= 25 else 2 if p <= 50 else 3 if p <= 75 else 4] += 1
        w(f"| {s} | " + " | ".join(str(b) for b in bins)
          + f" | {pct(st.mean(vals))} | {pct(max(vals))} |")
    w("")

    # ── validator health ─────────────────────────────────────────────
    w("## Validator health\n")
    w("Skip rates must be published: a skipped check earns half credit in `validity`, "
      "so a high skip rate inflates it. `validity_strict` counts skips as failures.\n")
    w("`graph_break_safe` is the old C5 check. It auto-passes any code that makes no "
      "`torch.compile` claim, so it is near-100% for every system and is **not** an "
      "execution metric — `execution_success` (the EXEC probe, which always runs the "
      "code) is. They are reported separately so the distinction is auditable.\n")
    w("| System | EXEC timeout | C5 skip | graph_break_safe | no extractable code |")
    w("|---|---|---|---|---|")
    for s in systems:
        rs = [r for r in records if r["system"] == s]
        if not rs:
            continue
        w(f"| {s} "
          f"| {pct(st.mean([r.get('execution_timeout', 0.0) for r in rs]))} "
          f"| {pct(st.mean([r.get('c5_skipped', 0.0) for r in rs]))} "
          f"| {pct(st.mean([r.get('graph_break_safe', float('nan')) for r in rs]))} "
          f"| {pct(1.0 - st.mean([r.get('has_code', 1.0) for r in rs]))} |")
    w("")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"\nSaved: {args.output}")

    # Figures are a nice-to-have; a plotting failure must never destroy an
    # analysis run that took ~75 minutes of GPU time to produce.
    try:
        _figures(records, systems, Path(args.figures))
        print(f"Saved figures: {args.figures}/")
    except ImportError:
        print("matplotlib not installed - skipped figures")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: figure generation failed ({type(exc).__name__}: {exc}); tables are unaffected")


def _figures(records: list[dict], systems: list[str], outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)

    # Primary metrics with bootstrap CIs.
    fig, axes = plt.subplots(1, len(PRIMARY_METRICS), figsize=(4.2 * len(PRIMARY_METRICS), 4))
    for ax, metric in zip(np.atleast_1d(axes), PRIMARY_METRICS):
        qm = by_query(records, metric)
        means, errs = [], []
        for s in systems:
            vals = np.array(list(qm.get(s, {}).values()))
            means.append(vals.mean() * 100 if len(vals) else 0)
            if len(vals) > 1:
                lo, hi = bootstrap_ci(vals - vals.mean())
                errs.append((hi - lo) / 2 * 100)
            else:
                errs.append(0)
        ax.bar(range(len(systems)), means, yerr=errs, capsize=4, color="#4C72B0")
        ax.set_xticks(range(len(systems)))
        ax.set_xticklabels([s.split("_")[0] for s in systems])
        ax.set_title(metric.replace("_", " "))
        ax.set_ylabel("%")
        ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(outdir / "primary_metrics.png", dpi=160)
    plt.close(fig)

    # Retrieval distribution — documents the bimodality the paper must discuss.
    fig, ax = plt.subplots(figsize=(7, 4))
    qm = by_query(records, "retrieval")
    data = [list(qm.get(s, {}).values()) for s in systems if qm.get(s)]
    labels = [s for s in systems if qm.get(s)]
    # `labels=` was renamed to `tick_labels=` in matplotlib 3.9; support both.
    tick_labels = [l.split("_")[0] for l in labels]
    boxes = [[v * 100 for v in d] for d in data]
    try:
        ax.boxplot(boxes, tick_labels=tick_labels)
    except TypeError:
        ax.boxplot(boxes, labels=tick_labels)
    ax.set_ylabel("retrieval score (%)")
    ax.set_title("Retrieval quality per query")
    fig.tight_layout()
    fig.savefig(outdir / "retrieval_distribution.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
