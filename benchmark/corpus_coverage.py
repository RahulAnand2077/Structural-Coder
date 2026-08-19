"""
corpus_coverage.py
==================
Measure how much of the PyTorch API surface the knowledge graph captures as
*callable* entities, against the Sphinx object inventory that the documentation
publishes.

This analyses the corpus; it does not modify it. No result reported elsewhere is
affected by running this.

  python benchmark/corpus_coverage.py
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.metrics import symbol_matches   # noqa: E402

INVENTORY_URL = "https://docs.pytorch.org/docs/stable/objects.inv"
CALLABLE_DOMAINS = ("py:function", "py:class", "py:method")
CALLABLE_LABELS = ("API_Class", "API_Function", "API_Method")


def fetch_inventory(url: str = INVENTORY_URL, cache: Path | None = None) -> dict[str, str]:
    """Return {dotted_name: sphinx_domain} from a Sphinx v2 inventory.

    Reads `cache` if present, otherwise downloads and caches. The docs host
    rejects urllib's default User-Agent with HTTP 403, so one is supplied.
    """
    cache = cache or (ROOT / "benchmark/outputs/objects.inv")
    if cache.exists():
        raw = cache.read_bytes()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "structural-coder/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    body = zlib.decompress(raw.split(b"\n", 4)[4]).decode("utf-8")
    out: dict[str, str] = {}
    for line in body.splitlines():
        m = re.match(r"^(.+?)\s+(\S+)\s+(-?\d+)\s+(\S*)\s+(.*)$", line)
        if m and m.group(2).startswith("py:"):
            out[m.group(1)] = m.group(2)
    return out


def graph_callables(nodes_csv: Path) -> list[str]:
    with nodes_csv.open(encoding="utf-8") as f:
        return [r["Name"] for r in csv.DictReader(f)
                if r["Label"] in CALLABLE_LABELS and r["Name"].strip()]


def coverage(pool, expected_sets) -> tuple[int, int]:
    hit = total = 0
    for symbols in expected_sets:
        for sym in symbols:
            total += 1
            if any(symbol_matches(sym, n) for n in pool):
                hit += 1
    return hit, total


def main() -> None:
    inv = fetch_inventory()
    inv_callable = {n for n, d in inv.items() if d in CALLABLE_DOMAINS}
    have = graph_callables(ROOT / "data/nodes.csv")

    truth = json.loads((ROOT / "benchmark/queries/ground_truth.json").read_text())["queries"]
    expected = [e["expected_symbols"] for e in truth if e["scope"] == "core"]

    h_now, total = coverage(have, expected)
    h_inv, _ = coverage(inv_callable | set(have), expected)

    by_domain = collections.Counter(inv.values())
    print("Sphinx inventory composition")
    for d, n in by_domain.most_common():
        if d.startswith("py:"):
            print(f"  {d:<16}{n:>6}")
    print(f"\ncallable entities in graph      {len(have):>6}")
    print(f"callable entities in inventory  {len(inv_callable):>6}"
          f"   ({len(inv_callable) / max(1, len(have)):.1f}x)")
    print(f"\nexpected benchmark symbols reachable as callable nodes")
    print(f"  current corpus        {h_now:>3}/{total}  {h_now / total:6.1%}")
    print(f"  + inventory merge     {h_inv:>3}/{total}  {h_inv / total:6.1%}"
          f"   (+{(h_inv - h_now) / total:.1%})")

    out = ROOT / "benchmark/outputs/corpus_coverage.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "inventory_url": INVENTORY_URL,
        "graph_callable_entities": len(have),
        "inventory_callable_entities": len(inv_callable),
        "expected_symbols_total": total,
        "covered_current": h_now,
        "covered_with_inventory": h_inv,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
