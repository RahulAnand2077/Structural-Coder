"""
make_tables.py
==============
Render the LaTeX tables for the manuscript directly from an evaluate.py run,
so reported numbers cannot drift from measured ones through transcription.

  python benchmark/make_tables.py benchmark/outputs/evaluation_full.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

LABEL = {
    "standalone": "Standalone LLM",
    "lexical_rag": "Lexical RAG",
    "graph_rag": "Graph-RAG (ours)",
}
ORDER = ["standalone", "lexical_rag", "graph_rag"]


def cell(entry: dict | None, bold: bool = False) -> str:
    if not entry or entry.get("n", 1) == 0:
        return "---"
    m, (lo, hi) = entry["mean"], entry["ci95"]
    body = f"{m:.3f} [{lo:.2f}, {hi:.2f}]"
    return f"\\textbf{{{m:.3f}}} [{lo:.2f}, {hi:.2f}]" if bold else body


def fmt_p(p: float) -> str:
    if p != p:                      # nan
        return "---"
    return "$<0.001$" if p < 0.001 else f"{p:.4f}"


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark/outputs/evaluation_full.json")
    data = json.loads(path.read_text())
    s = data["summary"]
    present = [k for k in ORDER if k in s]

    print("% ---- Generation quality (auto-generated; do not hand-edit) ----")
    print("\\begin{table}[t]")
    print("\\caption{Generation quality over 50 queries with 95\\% bootstrap confidence "
          "intervals. $S_{\\text{gen}}$ is the like-for-like comparison, since it excludes "
          "the retrieval term that the standalone system cannot earn. Compilation success "
          "requires the snippet to parse with all imports resolvable; execution success "
          "requires it to run to completion in a subprocess.}")
    print("\\label{tab:generation}")
    print("\\centering\\footnotesize")
    print("\\begin{tabular}{lccc}")
    print("\\toprule")
    print("\\textbf{Metric} & " + " & ".join(f"\\textbf{{{LABEL[k]}}}" for k in present) + "\\\\")
    print("\\midrule")
    rows = [
        ("Grounding", "grounding"),
        ("Validity (C0--C5)", "validity"),
        ("Compilation success", "compiles"),
        ("Execution success", "executes"),
        ("$S_{\\text{gen}}$", "final_gen"),
        ("$S_{\\text{final}}$", "final"),
    ]
    for label, key in rows:
        vals = [s[k].get(key) for k in present]
        means = [v["mean"] for v in vals if v]
        best = max(means) if means else None
        cells = [cell(v, bold=(v is not None and best is not None and v["mean"] == best)) for v in vals]
        print(f"{label} & " + " & ".join(cells) + "\\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")
    print()

    sig = s.get("significance", [])
    gen_metrics = {"grounding", "validity", "final_gen"}
    gen_sig = [r for r in sig if r["metric"] in gen_metrics]
    if not gen_sig:
        return
    print("% ---- Generation significance (auto-generated) ----")
    print("\\begin{table}[t]")
    print("\\caption{Paired significance of Graph-RAG against each baseline on generation "
          "quality, over per-query means.}")
    print("\\label{tab:gensig}")
    print("\\centering\\footnotesize")
    print("\\begin{tabular}{llrrrr}")
    print("\\toprule")
    print("\\textbf{Baseline} & \\textbf{Metric} & \\textbf{Base} & \\textbf{Ours} & "
          "\\textbf{Boot. $p$} & \\textbf{Wilc. $p$}\\\\")
    print("\\midrule")
    pretty = {"grounding": "Grounding", "validity": "Validity", "final_gen": "$S_{\\text{gen}}$"}
    for r in gen_sig:
        print(f"{LABEL.get(r['baseline'], r['baseline'])} & {pretty[r['metric']]} & "
              f"{r['baseline_mean']:.3f} & {r['graph_rag_mean']:.3f} & "
              f"{fmt_p(r['bootstrap_p'])} & {fmt_p(r['wilcoxon_p'])}\\\\")
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


if __name__ == "__main__":
    main()
