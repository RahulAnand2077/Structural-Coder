"""
measure_selfheal.py
===================
Measure the self-healing repair loop on code the benchmark already generated.

The repair loop is described as a contribution but no evaluation exercises it.
This replays stored answers through ActiveValidator's targeted repairs and
reports what the loop recovers. No LLM calls are made, so it is cheap and
deterministic.

  python benchmark/measure_selfheal.py benchmark/outputs/evaluation_v3.json
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.integration_pipeline.validator import ActiveValidator   # noqa: E402


def extract_code(answer: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", answer, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else answer).strip()


def score(report) -> float:
    total = max(1, len(report.checks))
    return sum(1.0 if c.status == "pass" else 0.5 if c.status == "skipped" else 0.0
               for c in report.checks) / total


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "benchmark/outputs/evaluation_v3.json")
    rows = json.loads((ROOT / path).read_text())["rows"] if not path.is_absolute() else \
           json.loads(path.read_text())["rows"]

    validator = ActiveValidator()
    per_system = defaultdict(lambda: {"before": [], "after": [], "fixed": 0, "n": 0})
    actions = Counter()
    iterations = []

    for row in rows:
        code = extract_code(row.get("answer", "") or "")
        if not code:
            continue
        sysname = row["system"]
        rep = validator.validate(code, target_hardware="cpu")
        before = score(rep)
        if before >= 1.0:
            per_system[sysname]["before"].append(before)
            per_system[sysname]["after"].append(before)
            per_system[sysname]["n"] += 1
            continue

        current, iters = code, 0
        while not rep.passed and iters < 3:
            healed, acts = validator.apply_targeted_fixes_with_actions(
                current, rep, target_hardware="cpu")
            actions.update(a for a in acts if a != "no_change")
            if healed == current:
                break
            current, iters = healed, iters + 1
            rep = validator.validate(current, target_hardware="cpu")

        after = score(rep)
        st = per_system[sysname]
        st["before"].append(before); st["after"].append(after); st["n"] += 1
        if after > before:
            st["fixed"] += 1
        iterations.append(iters)

    f = statistics.fmean
    print(f"{'system':<14}{'n':>5}{'validity before':>17}{'validity after':>16}{'improved':>10}")
    for s in ("standalone", "lexical_rag", "graph_rag"):
        st = per_system.get(s)
        if not st or not st["before"]:
            continue
        print(f"{s:<14}{st['n']:>5}{f(st['before']):>17.3f}{f(st['after']):>16.3f}"
              f"{st['fixed'] / max(1, st['n']):>9.1%}")

    print(f"\nrepair iterations: mean {f(iterations) if iterations else 0:.2f}, "
          f"max {max(iterations) if iterations else 0}")
    print("\nrepairs applied:")
    for act, n in actions.most_common():
        print(f"  {n:>5}x  {act}")

    out = ROOT / "benchmark/outputs/selfheal.json"
    out.write_text(json.dumps({
        "per_system": {s: {"n": v["n"], "before": f(v["before"]), "after": f(v["after"]),
                           "improved_frac": v["fixed"] / max(1, v["n"])}
                       for s, v in per_system.items() if v["before"]},
        "actions": dict(actions),
        "mean_iterations": f(iterations) if iterations else 0.0,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
