"""
extract_signatures.py
=====================
Resolve each callable node against the installed PyTorch and record its
signature and one-line summary.

Grounding supplies the LLM with correct API *names* but no argument constraints,
which is why compilation success improves while execution success does not.
Signatures close that gap. Introspection is used rather than scraping: it is
faster, exact, and matches the PyTorch version the code will actually run on.

  python benchmark/extract_signatures.py --nodes data/nodes_v2.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CALLABLE_LABELS = {"API_Class", "API_Function", "API_Method"}
MAX_SIG_CHARS = 240


def resolve(dotted: str):
    """Resolve a dotted path, trying progressively shorter module prefixes."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except Exception:
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
            return obj
        except Exception:
            return None
    return None


def summarise(obj) -> str:
    """First sentence of the docstring, if there is one."""
    doc = inspect.getdoc(obj) or ""
    for line in doc.splitlines():
        line = line.strip()
        if line:
            return line[:160]
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", default="data/nodes_v2.csv")
    ap.add_argument("--out", default="outputs/signatures.json")
    args = ap.parse_args()

    warnings.filterwarnings("ignore")
    with (ROOT / args.nodes).open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["Label"] in CALLABLE_LABELS and r["Name"].strip()]

    out: dict[str, dict] = {}
    resolved = signed = 0
    for r in rows:
        name = r["Name"].strip()
        obj = resolve(name)
        if obj is None:
            continue
        resolved += 1
        entry: dict[str, str] = {}
        try:
            entry["signature"] = f"{name.split('.')[-1]}{inspect.signature(obj)}"[:MAX_SIG_CHARS]
            signed += 1
        except (TypeError, ValueError):
            pass                       # C extensions often expose no signature
        doc = summarise(obj)
        if doc:
            entry["summary"] = doc
        if entry:
            out[name] = entry

    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=0, sort_keys=True))
    print(f"callable nodes      {len(rows):>7}")
    print(f"resolved in torch   {resolved:>7}  ({resolved/max(1,len(rows)):.1%})")
    print(f"with a signature    {signed:>7}  ({signed/max(1,len(rows)):.1%})")
    print(f"with any metadata   {len(out):>7}")
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
