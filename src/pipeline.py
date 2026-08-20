"""
pipeline.py — Global Pipeline
==============================
Single entry point for generating and comparing code across retrieval systems.

Every system is the same pipeline with a different retriever (src/retrievers.py)
and is scored through the identical path (src/metrics.py):

    A_standalone  no context            the standalone-LLM baseline
    B_gnn         trained HGT decoder   the proposed system
    C_lexical     keyword graph search  lexical RAG baseline
    D_random      random nodes          chance control
    E_bm25        BM25 over node text   structure-free retrieval control

Usage:
    python -m src.pipeline "How to use torch.compile with dynamic shapes?"
    python -m src.pipeline -q "FSDP setup" --systems A_standalone,B_gnn,C_lexical
"""

from __future__ import annotations

import argparse
import json
import time

from src.config import MODEL_NAME, SEEDS, TARGET_HARDWARE, TEMPERATURE
from src.graph_loader import CsvGraph
from src.metrics import evaluate
from src.query_encoder import GNNQueryPredictor
from src.retrievers import build_retrievers
from src.helpers import build_gnn_prompt, build_standalone_prompt, call_ollama


class Pipeline:
    """Runs any registered system over a query and scores it symmetrically."""

    def __init__(
        self,
        nodes_csv: str = "data/nodes.csv",
        edges_csv: str = "data/edges.csv",
        model_path: str = "outputs/best_model.pt",
        embeddings_pt: str = "outputs/gnn_embeddings.pt",
        quiet: bool = False,
    ) -> None:
        self._log = (lambda *a: None) if quiet else print

        self._log("Loading knowledge graph...")
        self.graph = CsvGraph(nodes_csv, edges_csv)
        self.graph.load()
        self._log(f"   {len(self.graph.nodes)} nodes, {len(self.graph.edges)} edges")

        self._log("Loading GNN model weights...")
        self.predictor = GNNQueryPredictor(
            model_path=model_path,
            embeddings_pt=embeddings_pt,
            nodes_csv=nodes_csv,
        )

        self._log("Building retrievers (BM25 index over node text)...")
        self.retrievers = build_retrievers(self.graph, self.predictor)
        self._log(f"Ready — systems: {', '.join(self.retrievers)}\n")

    # ── core ─────────────────────────────────────────────────────────

    def retrieve(self, query: str, system: str, top_k: int = 10, seed: int | None = None):
        """Retrieval only. Separated so the benchmark can cache it: for every
        system except D_random this is seed-independent, so a 5-seed sweep needs
        one retrieval per (query, system) rather than one per generation."""
        return self.retrievers[system].retrieve(query, top_k=top_k, seed=seed)

    def run(
        self,
        query: str,
        system: str = "B_gnn",
        model: str = MODEL_NAME,
        seed: int | None = None,
        temperature: float = TEMPERATURE,
        top_k: int = 10,
        target_hardware: str = TARGET_HARDWARE,
        nodes=None,
        keep_answer: bool = True,
    ) -> dict:
        """Generate and score one (query, system, seed) triple."""
        if system not in self.retrievers:
            raise KeyError(f"Unknown system {system!r}; known: {sorted(self.retrievers)}")

        t0 = time.time()
        if nodes is None:
            nodes = self.retrieve(query, system, top_k=top_k, seed=seed)
        t_ret = time.time() - t0

        prompt = build_standalone_prompt(query) if not nodes else build_gnn_prompt(query, nodes)

        t1 = time.time()
        answer, source = call_ollama(prompt, model, seed=seed, temperature=temperature)
        t_gen = time.time() - t1

        t2 = time.time()
        scores = evaluate(query, answer, nodes, target_hardware=target_hardware)
        t_val = time.time() - t2

        result = {
            "system": system,
            "query": query,
            "model": model,
            "seed": seed,
            "temperature": temperature,
            "source": source,
            "retrieved": [n.name for n in nodes[:10]],
            "latency_retrieval_sec": round(t_ret, 3),
            "latency_generation_sec": round(t_gen, 2),
            "latency_validation_sec": round(t_val, 2),
            "latency_sec": round(t_ret + t_gen + t_val, 2),
            **scores,
        }
        if keep_answer:
            # Persisted so metrics can be recomputed offline without re-running
            # the LLM — the sweep is ~4h and must be a one-time cost.
            result["answer"] = answer
            result["prompt"] = prompt
        return result

    # ── backward-compatible wrappers ─────────────────────────────────

    def system_a(self, query: str, model: str = MODEL_NAME, **kw) -> dict:
        return self.run(query, "A_standalone", model=model, **kw)

    def system_b(self, query: str, model: str = MODEL_NAME, top_k: int = 10, **kw) -> dict:
        return self.run(query, "B_gnn", model=model, top_k=top_k, **kw)

    def compare(
        self,
        query: str,
        model: str = MODEL_NAME,
        systems: tuple[str, ...] = ("A_standalone", "B_gnn"),
        seed: int | None = None,
        **kw,
    ) -> dict:
        """Run several systems on one query and pick the best by final_score."""
        runs = {s: self.run(query, s, model=model, seed=seed, **kw) for s in systems}
        winner = max(runs, key=lambda s: runs[s]["final_score"])
        # Ties within 1 point are not meaningful at this measurement precision.
        top = runs[winner]["final_score"]
        if sum(1 for r in runs.values() if abs(r["final_score"] - top) <= 0.01) > 1:
            winner = "TIE"
        out = {"query": query, "runs": runs, "winner": winner}

        # Legacy keys so benchmark/run_comparison.py and any saved-JSON readers
        # keep working: it expects system_a/system_b, a "gnn_path" list, and a
        # winner of "A"/"B"/"TIE" rather than a system key.
        if "A_standalone" in runs:
            out["system_a"] = runs["A_standalone"]
        if "B_gnn" in runs:
            out["system_b"] = runs["B_gnn"]
            runs["B_gnn"]["gnn_path"] = runs["B_gnn"]["retrieved"]
        if set(runs) == {"A_standalone", "B_gnn"}:
            out["winner"] = {"A_standalone": "A", "B_gnn": "B", "TIE": "TIE"}[winner]
        return out


# ─────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────

def _print_result(result: dict) -> None:
    print(f"\n{'='*80}\n Query: \"{result['query']}\"\n{'='*80}")
    for name, r in result["runs"].items():
        print(f"\n{'-'*80}\n {name}")
        print(
            f"    Ret: {r['retrieval']*100:3.0f}% | Grnd: {r['grounding']*100:3.0f}% | "
            f"Val: {r['validity']*100:3.0f}% (strict {r['validity_strict']*100:3.0f}%) | "
            f"Final: {r['final_score']*100:3.0f}% | {r['latency_sec']}s"
        )
        print(
            f"    compile={'ok' if r['compile_success'] else 'FAIL'}  "
            f"exec={'ok' if r['execution_success'] else 'FAIL'}"
            f"{'  (C5 skipped)' if r['c5_skipped'] else ''}"
        )
        if r["retrieved"]:
            print(f"    Retrieved: {', '.join(r['retrieved'][:5])}")
        print(f"{'-'*80}")
        print(r.get("answer", "")[:400])
    print(f"\n{'='*80}\n Winner: {result['winner']}\n{'='*80}\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Structural-Coder: multi-system comparison")
    p.add_argument("query", nargs="?", help="PyTorch coding query")
    p.add_argument("--query", "-q", dest="query_flag")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--systems", default="A_standalone,B_gnn",
                   help="comma-separated (A_standalone,B_gnn,C_lexical,D_random,E_bm25)")
    p.add_argument("--seed", type=int, default=SEEDS[0])
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--nodes", default="data/nodes.csv")
    p.add_argument("--edges", default="data/edges.csv")
    p.add_argument("--model-path", default="outputs/best_model.pt")
    p.add_argument("--embeddings", default="outputs/gnn_embeddings.pt")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    query = args.query or args.query_flag
    if not query:
        p.error("Provide a query as positional argument or --query")

    pipe = Pipeline(
        nodes_csv=args.nodes,
        edges_csv=args.edges,
        model_path=args.model_path,
        embeddings_pt=args.embeddings,
    )
    result = pipe.compare(
        query,
        model=args.model,
        systems=tuple(s.strip() for s in args.systems.split(",") if s.strip()),
        seed=args.seed,
        top_k=args.top_k,
    )

    if args.json:
        for r in result["runs"].values():
            r.pop("answer", None)
            r.pop("prompt", None)
        print(json.dumps(result, indent=2))
    else:
        _print_result(result)


if __name__ == "__main__":
    main()
