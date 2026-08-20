"""
rescore.py — Recompute metrics from persisted generations
==========================================================
Reads a sweep JSONL, recomputes every metric from the *saved* generated code,
and writes a new JSONL. No LLM calls: this is why run_multi_system.py persists
`answer`. A metric definition can change after a 90-minute sweep without paying
for the sweep again.

    python benchmark/rescore.py                      # sweep.jsonl -> sweep_rescored.jsonl
    python benchmark/rescore.py --workers 8

Retrieval is recomputed rather than read back from the record: it is
deterministic given (query, system, seed) and cheap, so the rescored file ends
up internally consistent instead of mixing old retrieval with new validation.

The expensive part is the EXEC/C5 subprocess probes (~2-4s each), so records are
validated across a process pool. Workers default to half the CPUs — each probe
imports torch, and oversubscribing thrashes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import evaluate  # noqa: E402

# Carried through unchanged; everything else is recomputed.
_PASSTHROUGH = (
    "system", "query", "model", "seed", "temperature", "source", "answer",
    "prompt", "retrieved", "latency_retrieval_sec", "latency_generation_sec",
)


def _score(payload: tuple) -> dict:
    query, answer, nodes, base = payload
    scores = evaluate(query, answer, nodes)
    out = dict(base)
    out.update(scores)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="benchmark/outputs/sweep.jsonl")
    ap.add_argument("--output", default="benchmark/outputs/sweep_rescored.jsonl")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    src_path = Path(args.input)
    records, header = [], None
    with src_path.open(encoding="utf-8") as fh:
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

    missing = [r for r in records if "answer" not in r]
    if missing:
        raise SystemExit(
            f"{len(missing)}/{len(records)} records have no persisted `answer` and "
            "cannot be rescored. Re-run the sweep with the current runner."
        )

    print(f"Rescoring {len(records)} records from {src_path} using {args.workers} workers")

    # Rebuild retrieval deterministically, cached per (query, system).
    from src.pipeline import Pipeline

    pipe = Pipeline(quiet=True)
    cache: dict[tuple, list] = {}
    payloads = []
    for r in records:
        key = (r["query"], r["system"], r["seed"] if r["system"] == "D_random" else None)
        if key not in cache:
            cache[key] = pipe.retrieve(
                r["query"], r["system"], top_k=args.top_k, seed=r["seed"]
            )
        base = {k: r[k] for k in _PASSTHROUGH if k in r}
        payloads.append((r["query"], r["answer"], cache[key], base))
    print(f"Retrieval rebuilt ({len(cache)} unique query/system pairs)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    n = 0
    with out_path.open("w", encoding="utf-8") as fh:
        if header:
            hdr = dict(header)
            hdr["rescored_from"] = str(src_path)
            fh.write(json.dumps(hdr) + "\n")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(_score, payloads, chunksize=4):
                fh.write(json.dumps(res) + "\n")
                n += 1
                if n % 25 == 0 or n == len(payloads):
                    rate = (time.time() - started) / n
                    print(
                        f"  [{n}/{len(payloads)}] ETA {(len(payloads)-n)*rate/60:.1f}m",
                        flush=True,
                    )

    print(f"\nDone in {(time.time()-started)/60:.1f} min -> {out_path}")
    print(f"Next: .venv/bin/python benchmark/analyze.py --input {out_path}")


if __name__ == "__main__":
    main()
