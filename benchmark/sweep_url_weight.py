"""
sweep_url_weight.py
===================
Ablate the weight given to documentation-URL matches in lexical scoring.

Downweighting URL evidence raises the callable share of the prompt sharply and
costs retrieval quality. This sweep locates the trade-off and justifies the
default of 2.0.

  python benchmark/sweep_url_weight.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.evaluate import callable_fraction, node_names   # noqa: E402
from benchmark.metrics import mrr, ndcg_at_k, recall_at_k       # noqa: E402
from src.graph_rag.retriever import GraphRAGRetriever           # noqa: E402
from src.research_pipeline.pipeline import CsvFirstResearchPipeline  # noqa: E402

WEIGHTS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def main() -> None:
    pipe = CsvFirstResearchPipeline(
        ROOT / "data/nodes.csv", ROOT / "data/edges.csv",
        ROOT / "outputs/gnn_embeddings.jsonl",
    )
    pipe.step3_gnn_training()

    truth = {e["query"]: e for e in
             json.loads((ROOT / "benchmark/queries/ground_truth.json").read_text())["queries"]}
    queries = [q for q in json.loads((ROOT / "benchmark/queries/queries_50.json").read_text())
               if truth[q]["scope"] == "core"]

    original = GraphRAGRetriever.W_URL_HIT
    rows = []
    print(f"{'W_URL':>6}{'recall@5':>11}{'recall@20':>11}{'MRR':>9}{'nDCG@10':>9}{'callable':>10}")
    try:
        for w in WEIGHTS:
            GraphRAGRetriever.W_URL_HIT = w
            acc = {k: [] for k in ("r5", "r20", "mrr", "ndcg", "callable")}
            for q in queries:
                ctx = pipe._gnn_retriever.retrieve(q, top_k=20)
                names, expected = node_names(ctx.nodes), truth[q]["expected_symbols"]
                acc["r5"].append(recall_at_k(expected, names, 5))
                acc["r20"].append(recall_at_k(expected, names, 20))
                acc["mrr"].append(mrr(expected, names))
                acc["ndcg"].append(ndcg_at_k(expected, names, 10))
                acc["callable"].append(callable_fraction(ctx.nodes))
            m = {k: statistics.fmean(v) for k, v in acc.items()}
            rows.append({"w_url": w, **m})
            mark = "  <- default" if w == original else ""
            print(f"{w:>6.1f}{m['r5']:>11.3f}{m['r20']:>11.3f}"
                  f"{m['mrr']:>9.3f}{m['ndcg']:>9.3f}{m['callable']:>10.3f}{mark}")
    finally:
        GraphRAGRetriever.W_URL_HIT = original

    out = ROOT / "benchmark/outputs/url_weight_sweep.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"queries": len(queries), "rows": rows}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
