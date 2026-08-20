"""
reembed_graph.py
================
Produce GNN structural embeddings for every node of an augmented graph, using
the already-trained HGT encoder.

The nodes merged from the object inventory carry no structural vector, so
topological expansion cannot reach them. HGT is inductive over node features, so
the trained weights apply to new nodes directly provided the input features match
what training used: 1024-dimensional text embeddings.

  python benchmark/encode_nodes.py --nodes data/nodes_v2.csv \
      --model mixedbread-ai/mxbai-embed-large-v1 --out outputs/text_embeddings_mxbai_v2.pt
  python benchmark/reembed_graph.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch_geometric.data import HeteroData

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.graph_rag.gnn_encoder import HeteroGraphEncoder   # noqa: E402
from src.integration_pipeline.graph_loader import CsvGraph  # noqa: E402


def build_hetero(graph: CsvGraph, feats: dict[int, torch.Tensor], dim: int,
                 allowed_edge_types: set[tuple] | None = None):
    """HeteroData whose x_dict carries the supplied text features."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for nid in sorted(graph.nodes):
        grouped[graph.nodes[nid].label or "Unknown"].append(nid)

    data, index_of, hetero_to_id = HeteroData(), {}, {}
    zero = torch.zeros(dim)
    for label, nids in grouped.items():
        x = torch.stack([feats.get(n, zero) for n in nids])
        data[label].x = x
        hetero_to_id[label] = nids
        for i, n in enumerate(nids):
            index_of[n] = (label, i)

    buckets: dict[tuple, list] = defaultdict(list)
    for e in graph.edges:
        if e.source in index_of and e.target in index_of:
            sl, si = index_of[e.source]
            dl, di = index_of[e.target]
            rel = e.relation or "RELATED_TO"
            buckets[(sl, rel, dl)].append([si, di])
            buckets[(dl, f"rev_{rel}", sl)].append([di, si])
    if allowed_edge_types is not None:
        # The trained HGT holds per-relation weights, so it can only be applied
        # to the relation schema it saw. Merged edges that create new
        # (src_type, rel, dst_type) combinations are dropped for this pass.
        dropped = {et for et in buckets if et not in allowed_edge_types}
        if dropped:
            print(f"  dropping {len(dropped)} edge types absent from training, e.g. {sorted(dropped)[:2]}")
        buckets = {et: v for et, v in buckets.items() if et in allowed_edge_types}
    for et, pairs in buckets.items():
        data[et].edge_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    return data, hetero_to_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="data/nodes_v2.csv")
    ap.add_argument("--edges", default="data/edges_v2.csv")
    ap.add_argument("--text", default="outputs/text_embeddings_mxbai_v2.pt")
    ap.add_argument("--checkpoint", default="outputs/best_model.pt")
    ap.add_argument("--out", default="outputs/gnn_embeddings_v2.jsonl")
    args = ap.parse_args()

    graph = CsvGraph(ROOT / args.nodes, ROOT / args.edges)
    graph.load()
    te = torch.load(ROOT / args.text, weights_only=False)
    dim = te["embeddings"].shape[1]
    feats = {nid: te["embeddings"][i].to(torch.float32)
             for i, nid in enumerate(te["node_ids"])}
    print(f"graph {len(graph.nodes)} nodes / {len(graph.edges)} edges; features {dim}-D")

    ck = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["model_config"]
    meta = json.loads((ROOT / "outputs/hetero_metadata.json").read_text())
    allowed = {tuple(et) for et in meta["edge_types"]}
    data, hetero_to_id = build_hetero(graph, feats, dim, allowed_edge_types=allowed)

    # Present the encoder with the exact training schema so per-relation
    # parameters line up, even where the merged graph has no edges of a type.
    schema = (meta["node_types"], [tuple(et) for et in meta["edge_types"]])
    enc = HeteroGraphEncoder(
        metadata=schema, in_channels=dim,
        hidden_channels=cfg["hidden_channels"], out_channels=cfg["out_channels"],
        num_layers=cfg["num_layers"], dropout=cfg["dropout"],
    )
    state = {k[len("encoder."):]: v for k, v in ck["model_state"].items()
             if k.startswith("encoder.")}
    missing, unexpected = enc.load_state_dict(state, strict=True)
    print(f"loaded weights: {len(state)} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
    if missing:
        print(f"  first missing: {missing[:3]}")

    enc.eval()
    with torch.no_grad():
        z = enc(data.x_dict, data.edge_index_dict)
    z = {k: torch.nn.functional.normalize(v, p=2, dim=1) for k, v in z.items()}

    names = {}
    with (ROOT / args.nodes).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["Name"].strip():
                names[int(r["Id"])] = r["Name"].strip()

    dest = ROOT / args.out
    written = 0
    with dest.open("w", encoding="utf-8") as f:
        for label, nids in hetero_to_id.items():
            vecs = z[label]
            for i, nid in enumerate(nids):
                rec = {"element_id": f"4:local:{nid}", "node_type": label,
                       "embedding": [round(x, 6) for x in vecs[i].tolist()]}
                if nid in names:
                    rec["display_name"] = names[nid]
                f.write(json.dumps(rec) + "\n")
                written += 1
    print(f"\nwrote {dest}  ({written} nodes x {cfg['out_channels']}-D)")


if __name__ == "__main__":
    main()
