"""
failure_taxonomy.py
===================
Classify why generated programs that compile fail to execute.

Compilation success improves markedly with graph grounding while execution
success does not follow. This groups the runtime failures so the divergence can
be explained rather than only observed.

  python benchmark/failure_taxonomy.py benchmark/outputs/evaluation_v3.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Ordered: the first matching rule wins, so put the specific before the general.
RULES = [
    ("wrong API name",       r"AttributeError: module|has no attribute|cannot import name"),
    ("wrong argument",       r"unexpected keyword argument|missing \d+ required|takes \d+ positional|got an unexpected"),
    ("wrong shape or dtype", r"size of tensor|shape.*invalid|Expected.*tensor|mat1 and mat2|must match|dtype"),
    ("undefined name",       r"NameError|is not defined"),
    ("missing resource",     r"FileNotFoundError|No such file|ConnectionError|urlopen|download"),
    ("needs hardware",       r"CUDA|NCCL|distributed|process group|no GPU"),
    ("value error",          r"ValueError"),
    ("not implemented",      r"NotImplementedError|RuntimeError: .*not implemented"),
    ("timeout",              r"timeout"),
]


def classify(detail: str) -> str:
    for label, pattern in RULES:
        if re.search(pattern, detail, flags=re.IGNORECASE):
            return label
    return "other"


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark/outputs/evaluation_v3.json")
    rows = json.loads((path if path.is_absolute() else ROOT / path).read_text())["rows"]

    by_system: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    examples: dict[str, str] = {}

    for r in rows:
        if r.get("compiles") == 1.0 and r.get("executes") == 0.0:
            label = classify(r.get("exec_detail", "") or "")
            by_system[r["system"]][label] += 1
            totals[label] += 1
            examples.setdefault(label, (r.get("exec_detail", "") or "")[:88])

    n = sum(totals.values())
    print(f"programs that compiled but failed to run: {n}\n")
    print(f"{'failure mode':<22}{'total':>7}{'std':>7}{'lex':>7}{'ours':>7}   example")
    for label, count in totals.most_common():
        print(f"{label:<22}{count:>7}"
              f"{by_system['standalone'][label]:>7}"
              f"{by_system['lexical_rag'][label]:>7}"
              f"{by_system['graph_rag'][label]:>7}   {examples[label][:52]}")

    out = ROOT / "benchmark/outputs/failure_taxonomy.json"
    out.write_text(json.dumps({
        "compiled_but_failed": n,
        "totals": dict(totals),
        "by_system": {s: dict(c) for s, c in by_system.items()},
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
