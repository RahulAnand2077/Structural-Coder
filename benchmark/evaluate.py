"""
evaluate.py
===========
Reviewer-grade evaluation for Structural-Coder.

Three systems, one grader, one scoring formula:

  standalone    LLM with no retrieval context
  lexical_rag   LLM + keyword-only GraphRetriever context   (ablation baseline)
  graph_rag     LLM + GNN-guided GraphRAGRetriever context  (proposed system)

Reported per system
-------------------
  retrieval    Recall@5, Recall@20, MRR, nDCG@10 against ground_truth.json,
               plus graph_coverage — the fraction of expected symbols that exist
               in the corpus at all, which is the ceiling on recall
  grounding    fraction of retrieved API symbols reused in the answer
  validity     C0-C5 pass rate (skip = 0.5)
  compiles     answer parses and every import resolves
  executes     answer runs to completion in a subprocess  (--allow-exec)
  final        0.4*retrieval + 0.6*(0.5*grounding + 0.5*validity)
  final_gen    0.5*grounding + 0.5*validity — the retrieval-free, like-for-like
               number, since a system with no retriever cannot earn the 0.4 term

Statistics
----------
--samples N repetitions per query. Means carry percentile bootstrap 95% CIs.
Each baseline is tested against graph_rag with a paired bootstrap and a Wilcoxon
signed-rank test over per-query means.

Usage
-----
  python benchmark/evaluate.py --no-llm                    # retrieval only, no Ollama
  python benchmark/evaluate.py --samples 3
  python benchmark/evaluate.py --samples 3 --allow-exec --queries-file benchmark/queries/queries_50.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.metrics import (                                    # noqa: E402
    Interval, bootstrap_ci, check_compiles, check_executes, graph_covers,
    mrr, ndcg_at_k, paired_bootstrap_p, recall_at_k, wilcoxon_signed_rank_p,
)
from src.integration_pipeline.retriever import GraphRetriever      # noqa: E402
from src.research_pipeline.pipeline import CsvFirstResearchPipeline  # noqa: E402

SYSTEMS = ("standalone", "lexical_rag", "graph_rag")
BASELINE_PROMPT = (
    "You are a PyTorch 2.x coding expert. Write complete, runnable Python code "
    "with proper imports for the following:\n\n{query}\n\nUse ```python code blocks."
)


def display_name(node) -> str:
    """The name a node presents to the prompt: its symbol, else its URL stem."""
    import re
    name = node.name.strip()
    if not name and node.url:
        m = re.search(r"/([^/]+?)\.html$", node.url)
        name = m.group(1) if m else ""
    return name


def node_names(nodes) -> list[str]:
    """Ranked display names for a retrieved context."""
    return [display_name(n) for n in nodes]


CALLABLE_LABELS = {"api_class", "api_function", "api_method"}


def callable_fraction(nodes) -> float:
    """Share of the top-5 prompt slots that are callable APIs rather than doc pages.

    The prompt builder shows only the first five nodes, so this measures how much
    of the LLM's grounding budget is spent on importable symbols.
    """
    top = nodes[:5]
    if not top:
        return 0.0
    return sum(1 for n in top if (n.label or "").lower() in CALLABLE_LABELS) / len(top)


def evaluate_once(pipeline, lexical, system, query, truth, args, all_names):
    """Run one system on one query and return its metric row."""
    t0 = time.time()

    if system == "graph_rag":
        ctx = pipeline._gnn_retriever.retrieve(query=query, top_k=args.top_k, seed_k=4, expansion_hops=1)
        nodes = ctx.nodes
    elif system == "lexical_rag":
        ctx = lexical.retrieve(query=query, mode="detective", top_k=args.top_k, ranking_profile="balanced")
        nodes = ctx.nodes
    else:
        nodes = []

    names = node_names(nodes)
    expected = truth.get("expected_symbols", [])
    scope = truth.get("scope", "core")

    row = {
        "query": query, "system": system, "scope": scope,
        "recall@5":  recall_at_k(expected, names, 5),
        "recall@20": recall_at_k(expected, names, 20),
        "mrr":       mrr(expected, names),
        "ndcg@10":   ndcg_at_k(expected, names, 10),
        "graph_coverage": graph_covers(expected, all_names),
        "token_hit": pipeline._token_hit_score(query, nodes) if nodes else 0.0,
        "callable_top5": callable_fraction(nodes),
    }

    if args.no_llm:
        row.update(grounding=None, validity=None, compiles=None, executes=None,
                   final=None, final_gen=None, answer="", latency_sec=time.time() - t0)
        return row

    if system == "standalone":
        from benchmark.run_comparison import call_ollama
        answer = call_ollama(BASELINE_PROMPT.format(query=query), args.model)
    else:
        answer = pipeline._generate_answer_for_context(
            query=query, nodes=nodes, model=args.model, use_ollama=True
        )["answer"]

    # Grounding is measured against the graph_rag context for every system, so all
    # three are asked to hit the same target set of symbols.
    ground_ctx = nodes if system == "graph_rag" else pipeline._gnn_retriever.retrieve(
        query=query, top_k=args.top_k, seed_k=4, expansion_hops=1
    ).nodes
    grounding = pipeline._grounding_score(answer, ground_ctx, query=query)
    validity = pipeline._code_validity_score(answer, target_hardware=args.target_hardware)

    code = pipeline._extract_code_candidate(answer)
    outcome = check_executes(code, args.exec_timeout) if args.allow_exec else check_compiles(code)

    # Identical formula for every system. `retrieval` is genuinely 0 for
    # standalone; final_gen is the comparison that does not penalise that.
    retrieval = row["token_hit"]
    final_gen = 0.5 * grounding + 0.5 * validity
    row.update(
        grounding=grounding, validity=validity,
        compiles=float(outcome.compiles),
        executes=float(outcome.executes) if args.allow_exec else None,
        exec_detail=outcome.detail,
        final=0.4 * retrieval + 0.6 * final_gen,
        final_gen=final_gen,
        answer=answer[:200].replace("\n", " "),
        latency_sec=time.time() - t0,
    )
    return row


def aggregate(rows, metric, scope_filter=None):
    """Per-query means for one metric, then a bootstrap CI over queries."""
    per_query = defaultdict(list)
    for r in rows:
        if r.get(metric) is None:
            continue
        if scope_filter and r["scope"] not in scope_filter:
            continue
        per_query[r["query"]].append(r[metric])
    means = {q: statistics.fmean(v) for q, v in per_query.items()}
    return means, bootstrap_ci(list(means.values()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nodes", default="data/nodes.csv")
    p.add_argument("--edges", default="data/edges.csv")
    p.add_argument("--embedding-cache", default="outputs/gnn_embeddings.jsonl")
    p.add_argument("--text-embeddings", default="", help="node text embeddings (.pt) enabling the semantic channel")
    p.add_argument("--w-text", type=float, default=4.0)
    p.add_argument("--queries-file", default="benchmark/queries/queries_50.json")
    p.add_argument("--ground-truth", default="benchmark/queries/ground_truth.json")
    p.add_argument("--model", default="llama3.1:8b")
    p.add_argument("--systems", default=",".join(SYSTEMS))
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--samples", type=int, default=1, help="repetitions per query (LLM sampling variance)")
    p.add_argument("--target-hardware", default="cpu")
    p.add_argument("--no-llm", action="store_true", help="retrieval metrics only; no Ollama needed")
    p.add_argument("--allow-exec", action="store_true", help="EXECUTE generated code to measure execution accuracy")
    p.add_argument("--exec-timeout", type=int, default=60)
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N queries (0 = all)")
    p.add_argument("--output-json", default="benchmark/outputs/evaluation.json")
    p.add_argument("--output-report", default="benchmark/outputs/evaluation_report.md")
    args = p.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip() in SYSTEMS]
    queries = json.loads((ROOT / args.queries_file).read_text(encoding="utf-8"))
    gt_raw = json.loads((ROOT / args.ground_truth).read_text(encoding="utf-8"))
    truth = {e["query"]: e for e in gt_raw["queries"]}
    if args.limit:
        queries = queries[:args.limit]
    missing = [q for q in queries if q not in truth]
    if missing:
        print(f"  warning: {len(missing)} queries lack ground-truth annotation; "
              f"they are excluded from retrieval metrics", file=sys.stderr)

    print("Loading graph and embeddings…")
    pipeline = CsvFirstResearchPipeline(
        nodes_csv=str(ROOT / args.nodes),
        edges_csv=str(ROOT / args.edges),
        embedding_cache=str(ROOT / args.embedding_cache),
    )
    rep = pipeline.step3_gnn_training()
    print(f"  {rep.details}")
    if args.text_embeddings:
        import torch
        from sentence_transformers import SentenceTransformer
        from src.graph_rag.retriever import GraphRAGRetriever
        te = torch.load(ROOT / args.text_embeddings, weights_only=False)
        GraphRAGRetriever.W_TEXT = args.w_text
        base = pipeline._gnn_retriever
        pipeline._gnn_retriever = GraphRAGRetriever(
            graph=pipeline.graph, node_ids=base.node_ids, embeddings=base.embeddings,
            text_embeddings=te["embeddings"], text_node_ids=te["node_ids"],
            query_encoder=SentenceTransformer(te["model"],
                device="mps" if torch.backends.mps.is_available() else "cpu"),
        )
        print(f"  semantic channel enabled: {te['model']} w_text={args.w_text}")

    lexical = GraphRetriever(pipeline.graph)
    all_names = [display_name(n) for n in pipeline.graph.nodes.values()]
    all_names = [n for n in all_names if n]

    if args.allow_exec:
        print("  WARNING: --allow-exec runs model-generated code in a subprocess.")

    rows: list[dict] = []
    total = len(queries) * len(systems) * args.samples
    done = 0
    partial = ROOT / args.output_json
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial = partial.with_suffix(".partial.json")
    t_start = time.time()
    for query in queries:
        t = truth.get(query, {"expected_symbols": [], "scope": "unannotated"})
        for system in systems:
            for _ in range(args.samples):
                rows.append(evaluate_once(pipeline, lexical, system, query, t, args, all_names))
                done += 1
                elapsed = time.time() - t_start
                eta = (elapsed / done) * (total - done) / 60 if done else 0
                print(f"  [{done}/{total}] eta {eta:5.1f}m  {system:<12} {query[:40]}", flush=True)
                # Persist after every row; a 100-minute run must survive interruption.
                partial.write_text(json.dumps(rows))
    print()

    report = build_report(rows, systems, args)
    out_json = ROOT / args.output_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"config": vars(args), "rows": rows, "summary": report["summary"]}, indent=2))
    (ROOT / args.output_report).write_text(report["markdown"])
    print(report["console"])
    print(f"\n  JSON   : {out_json}\n  Report : {ROOT / args.output_report}")


def build_report(rows, systems, args) -> dict:
    core = {"core"}
    retrieval_metrics = ["recall@5", "recall@20", "mrr", "ndcg@10", "graph_coverage"]
    gen_metrics = ["grounding", "validity", "compiles"] + ([] if args.no_llm else ["final_gen", "final"])
    if args.allow_exec:
        gen_metrics.insert(3, "executes")

    summary: dict = {}
    by_sys = {s: [r for r in rows if r["system"] == s] for s in systems}

    lines = ["# Structural-Coder evaluation", "",
             f"- queries: {len({r['query'] for r in rows})}",
             f"- samples per query: {args.samples}",
             f"- model: {'(retrieval only)' if args.no_llm else args.model}",
             f"- execution accuracy: {'measured' if args.allow_exec else 'not measured (--allow-exec off)'}",
             "",
             "## Retrieval (core-scope queries only)", "",
             "Recall/MRR/nDCG are computed against annotated expected API symbols. "
             "`graph_coverage` is the fraction of those symbols present anywhere in the "
             "24,485-node corpus, and is the ceiling on achievable recall.", "",
             "| System | " + " | ".join(retrieval_metrics) + " |",
             "|---|" + "---|" * len(retrieval_metrics)]

    for s in systems:
        cells = []
        summary.setdefault(s, {})
        for m in retrieval_metrics:
            _, ci = aggregate(by_sys[s], m, core)
            summary[s][m] = {"mean": ci.mean, "ci95": [ci.lo, ci.hi], "n": ci.n}
            cells.append(f"{ci.mean:.3f} [{ci.lo:.2f}, {ci.hi:.2f}]")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")

    lines += ["", "## Generation (all queries)", "",
              "| System | " + " | ".join(gen_metrics) + " |",
              "|---|" + "---|" * len(gen_metrics)]
    for s in systems:
        cells = []
        for m in gen_metrics:
            _, ci = aggregate(by_sys[s], m)
            summary[s][m] = {"mean": ci.mean, "ci95": [ci.lo, ci.hi], "n": ci.n}
            cells.append(f"{ci.mean:.3f} [{ci.lo:.2f}, {ci.hi:.2f}]" if ci.n else "—")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")

    lines += ["", "## Significance vs graph_rag", "",
              "Paired over per-query means. `bootstrap_p` is a two-sided paired "
              "percentile bootstrap; `wilcoxon_p` is the signed-rank test "
              "(nan when fewer than 6 non-tied pairs).", "",
              "| Baseline | Metric | baseline | graph_rag | delta | bootstrap_p | wilcoxon_p |",
              "|---|---|---|---|---|---|---|"]
    test_metrics = ["recall@5", "mrr", "ndcg@10"] + ([] if args.no_llm else ["grounding", "validity", "final_gen"])
    summary["significance"] = []
    for s in systems:
        if s == "graph_rag":
            continue
        for m in test_metrics:
            scope = core if m in retrieval_metrics else None
            b_means, _ = aggregate(by_sys[s], m, scope)
            g_means, _ = aggregate(by_sys["graph_rag"], m, scope)
            shared = sorted(set(b_means) & set(g_means))
            if not shared:
                continue
            a = [b_means[q] for q in shared]
            b = [g_means[q] for q in shared]
            bp = paired_bootstrap_p(b, a)
            wp = wilcoxon_signed_rank_p(b, a)
            delta = statistics.fmean(b) - statistics.fmean(a)
            summary["significance"].append(
                {"baseline": s, "metric": m, "baseline_mean": statistics.fmean(a),
                 "graph_rag_mean": statistics.fmean(b), "delta": delta,
                 "bootstrap_p": bp, "wilcoxon_p": wp, "n_pairs": len(shared)}
            )
            lines.append(
                f"| {s} | {m} | {statistics.fmean(a):.3f} | {statistics.fmean(b):.3f} | "
                f"{delta:+.3f} | {bp:.4f} | {wp:.4f} |"
            )

    lines += ["", "## Prompt-slot composition", "",
              "Share of the five prompt slots holding a callable API "
              "(API_Class / API_Function / API_Method) rather than a documentation page.", ""]
    for s_ in systems:
        callable_means, ci = aggregate(by_sys.get(s_, []), "callable_top5")
        if callable_means:
            summary.setdefault(s_, {})["callable_top5"] = {"mean": ci.mean, "ci95": [ci.lo, ci.hi]}
            lines.append(f"- **{s_}**: {ci.mean:.1%} callable  [{ci.lo:.1%}, {ci.hi:.1%}]")

    md = "\n".join(lines)
    return {"summary": summary, "markdown": md, "console": "\n" + md}


if __name__ == "__main__":
    main()
