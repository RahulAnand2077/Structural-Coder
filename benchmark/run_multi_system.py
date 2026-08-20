"""
run_multi_system.py — Multi-system, multi-seed benchmark sweep
===============================================================
Runs every registered system over every query for every seed and appends one
JSON object per generation to a JSONL file.

    python benchmark/run_multi_system.py                      # full sweep
    python benchmark/run_multi_system.py --limit 2 --seeds 1  # smoke test

Design notes:

* **Resumable.** Each (query, system, seed) triple is keyed and skipped if
  already present in the output file. A ~4h sweep must survive a crash, a
  reboot, or a Ctrl-C without losing completed work.
* **Retrieval is cached per (query, system).** Only D_random depends on the
  seed, so a 5-seed sweep needs ~250 retrievals rather than 1250.
* **Generated code is persisted.** Metrics can then be recomputed offline by
  benchmark/analyze.py without paying for the LLM again.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import MODEL_NAME, SEEDS, SYSTEMS, TEMPERATURE  # noqa: E402
from src.pipeline import Pipeline  # noqa: E402

# Retrieval for these is a pure function of the query, so it is computed once
# and reused across seeds. D_random is deliberately excluded.
SEED_INDEPENDENT = {"A_standalone", "B_gnn", "C_lexical", "E_bm25"}


def _key(rec: dict) -> tuple:
    return (rec["query"], rec["system"], rec["seed"])


def load_done(path: Path) -> set[tuple]:
    """Read completed triples so a restart resumes instead of redoing work."""
    done: set[tuple] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn final line from a killed run
            if rec.get("_type") == "run_header":
                continue
            done.add(_key(rec))
    return done


def _provenance(model: str) -> dict:
    def sh(cmd: list[str]) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
        except Exception:
            return ""

    digest = ""
    for line in sh(["ollama", "list"]).splitlines():
        if line.startswith(model.split(":")[0]) and model in line:
            parts = line.split()
            if len(parts) > 1:
                digest = parts[1]
            break

    return {
        "_type": "run_header",
        "model": model,
        "model_digest": digest,
        "temperature": TEMPERATURE,
        "commit": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--porcelain"])),
        "gpu": sh(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-system multi-seed benchmark sweep")
    p.add_argument("--model", default=MODEL_NAME)
    p.add_argument("--queries-file", default="benchmark/queries/queries_50.json")
    p.add_argument("--output", default="benchmark/outputs/sweep.jsonl")
    p.add_argument("--systems", default=",".join(SYSTEMS))
    p.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--limit", type=int, default=0, help="only the first N queries (smoke test)")
    p.add_argument("--restart", action="store_true", help="ignore existing results and start over")
    args = p.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    queries = json.loads(Path(args.queries_file).read_text(encoding="utf-8"))
    if args.limit:
        queries = queries[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.restart and out_path.exists():
        out_path.rename(out_path.with_suffix(".jsonl.bak"))

    done = load_done(out_path)
    total = len(queries) * len(systems) * len(seeds)
    todo = total - sum(
        1 for q in queries for s in systems for sd in seeds if (q, s, sd) in done
    )

    print("=" * 78)
    print("  Multi-system sweep")
    print(f"  model={args.model}  queries={len(queries)}  systems={len(systems)}  seeds={len(seeds)}")
    print(f"  total={total}  already done={total - todo}  to run={todo}")
    print(f"  output={out_path}")
    print("=" * 78)
    if todo == 0:
        print("Nothing to do.")
        return

    pipe = Pipeline()
    with out_path.open("a", encoding="utf-8") as fh:
        if not done:
            fh.write(json.dumps(_provenance(args.model)) + "\n")
            fh.flush()

        retrieval_cache: dict[tuple[str, str], list] = {}
        started = time.time()
        n = 0

        for qi, query in enumerate(queries, 1):
            for system in systems:
                for seed in seeds:
                    if (query, system, seed) in done:
                        continue

                    ck = (query, system)
                    if system in SEED_INDEPENDENT:
                        if ck not in retrieval_cache:
                            retrieval_cache[ck] = pipe.retrieve(
                                query, system, top_k=args.top_k, seed=seed
                            )
                        nodes = retrieval_cache[ck]
                    else:
                        nodes = pipe.retrieve(query, system, top_k=args.top_k, seed=seed)

                    rec = pipe.run(
                        query, system, model=args.model, seed=seed,
                        top_k=args.top_k, nodes=nodes, keep_answer=True,
                    )
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()  # crash-safe: never lose more than the in-flight item

                    n += 1
                    rate = (time.time() - started) / n
                    eta = (todo - n) * rate
                    print(
                        f"  [{n}/{todo}] q{qi} {system:<13} seed={seed} "
                        f"val={rec['validity']*100:3.0f}% cmp={int(rec['compile_success'])} "
                        f"exec={int(rec['execution_success'])} fin={rec['final_score']*100:3.0f}% "
                        f"({rec['latency_sec']}s)  ETA {eta/60:.0f}m",
                        flush=True,
                    )

    print(f"\nDone in {(time.time() - started)/60:.1f} min -> {out_path}")
    print("Next: .venv/bin/python benchmark/analyze.py")


if __name__ == "__main__":
    main()
