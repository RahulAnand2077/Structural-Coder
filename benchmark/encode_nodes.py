"""
encode_nodes.py
===============
Encode node text with a sentence encoder so queries can be matched semantically
rather than only by keyword.

The GNN embeddings encode graph position, not language, which is why retrieval
must currently enter the graph through lexical anchors. This produces the missing
text channel.

  python benchmark/encode_nodes.py --nodes data/nodes_v2.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def node_text(row: dict) -> str:
    """Readable description of a node for the encoder.

    Dotted paths are split so the encoder sees words: torch.nn.functional.relu
    becomes "torch nn functional relu", which matches natural-language queries
    far better than the raw symbol.
    """
    name = row.get("Name", "").strip()
    url = row.get("URL", "")
    if not name and url:
        m = re.search(r"/([^/]+?)\.html$", url)
        name = m.group(1) if m else ""
    words = name.replace(".", " ").replace("_", " ")
    label = row.get("Label", "").replace("API_", "").replace("_", " ")
    return f"{words} ({label})".strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="data/nodes.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    nodes_path = ROOT / args.nodes
    with nodes_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r["Id"]) for r in rows]
    texts = [node_text(r) for r in rows]
    print(f"encoding {len(texts)} nodes with {args.model}")
    print(f"  sample: {texts[:3]}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    vecs = model.encode(
        texts, batch_size=args.batch_size, convert_to_tensor=True,
        normalize_embeddings=True, show_progress_bar=True,
    ).cpu()

    out = ROOT / (args.out or f"outputs/text_embeddings_{nodes_path.stem}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"node_ids": ids, "embeddings": vecs, "model": args.model}, out)
    print(f"\nwrote {out}  shape={tuple(vecs.shape)}  device={device}")


if __name__ == "__main__":
    main()
