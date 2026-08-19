"""
merge_inventory.py
==================
Merge PyTorch's Sphinx object inventory into the knowledge graph, adding the
callable API entities the original crawler did not extract.

Writes a NEW dataset (data/nodes_v2.csv, data/edges_v2.csv). The original files
are left untouched so every previously reported result stays reproducible.

  python benchmark/merge_inventory.py
  python benchmark/evaluate.py --no-llm --nodes data/nodes_v2.csv --edges data/edges_v2.csv
"""
from __future__ import annotations

import csv
import json
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark.corpus_coverage import fetch_inventory   # noqa: E402

BASE_URL = "https://docs.pytorch.org/docs/stable/"
DOMAIN_TO_LABEL = {
    "py:function": "API_Function",
    "py:class": "API_Class",
    "py:method": "API_Method",
}


def load_inventory_entries() -> list[tuple[str, str, str]]:
    """(dotted_name, label, absolute_url) for callable entities."""
    cache = ROOT / "benchmark/outputs/objects.inv"
    if not cache.exists():
        fetch_inventory()                     # populates the cache
    raw = cache.read_bytes()
    body = zlib.decompress(raw.split(b"\n", 4)[4]).decode("utf-8")
    out = []
    for line in body.splitlines():
        m = re.match(r"^(.+?)\s+(\S+)\s+(-?\d+)\s+(\S*)\s+(.*)$", line)
        if not m:
            continue
        name, domain, uri = m.group(1), m.group(2), m.group(4)
        label = DOMAIN_TO_LABEL.get(domain)
        if not label:
            continue
        uri = uri.replace("$", name)          # Sphinx shorthand for "anchor == name"
        out.append((name, label, BASE_URL + uri))
    return out


def main() -> None:
    nodes_csv, edges_csv = ROOT / "data/nodes.csv", ROOT / "data/edges.csv"
    with nodes_csv.open(encoding="utf-8") as f:
        nodes = list(csv.DictReader(f))
    with edges_csv.open(encoding="utf-8") as f:
        edges = list(csv.DictReader(f))

    existing_names = {r["Name"].strip().lower() for r in nodes if r["Name"].strip()}
    # doc pages, keyed by their page path, so new symbols can attach to the graph
    page_of: dict[str, int] = {}
    for r in nodes:
        url = r.get("URL", "")
        if url:
            page_of.setdefault(url.split("#")[0].rstrip("/").split("/")[-1], int(r["Id"]))

    next_id = max(int(r["Id"]) for r in nodes) + 1
    added_nodes, added_edges = [], []
    name_to_id: dict[str, int] = {}
    skipped = 0

    for name, label, url in sorted(load_inventory_entries()):
        if name.lower() in existing_names:
            skipped += 1
            continue
        nid = next_id
        next_id += 1
        added_nodes.append({"Id": str(nid), "Label": label, "Name": name, "URL": url})
        name_to_id[name] = nid
        # attach to the documentation page that declares it
        page = url.split("#")[0].rstrip("/").split("/")[-1]
        if page in page_of:
            added_edges.append({"Source": str(page_of[page]), "Target": str(nid), "Type": "CONTAINS"})

    # parent -> member containment among the newly added symbols
    for name, nid in name_to_id.items():
        parent = name.rsplit(".", 1)[0]
        if parent in name_to_id and parent != name:
            added_edges.append({"Source": str(name_to_id[parent]), "Target": str(nid), "Type": "CONTAINS"})

    out_nodes, out_edges = ROOT / "data/nodes_v2.csv", ROOT / "data/edges_v2.csv"
    with out_nodes.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Id", "Label", "Name", "URL"])
        w.writeheader(); w.writerows(nodes); w.writerows(added_nodes)
    with out_edges.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Source", "Target", "Type"])
        w.writeheader(); w.writerows(edges); w.writerows(added_edges)

    summary = {
        "nodes_before": len(nodes), "nodes_added": len(added_nodes),
        "nodes_after": len(nodes) + len(added_nodes),
        "edges_before": len(edges), "edges_added": len(added_edges),
        "edges_after": len(edges) + len(added_edges),
        "skipped_already_present": skipped,
    }
    (ROOT / "benchmark/outputs/merge_summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(f"  {k:<26}{v:>8}")
    print(f"\nwrote {out_nodes}\nwrote {out_edges}")
    print("\nNote: added nodes have no GNN embedding. The retriever scores them\n"
          "lexically and by degree; topological expansion still runs over the\n"
          "original 24,485 embedded nodes.")


if __name__ == "__main__":
    main()
