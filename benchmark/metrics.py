"""
metrics.py
==========
Retrieval, generation and statistical metrics for the Structural-Coder benchmark.

Kept separate from the runner so each metric can be unit-tested against a fixed
input without standing up the graph or an LLM.
"""
from __future__ import annotations

import ast
import importlib.util
import math
import random
import subprocess
import sys
import tempfile
import os
from dataclasses import dataclass, field
from typing import Sequence


# ─────────────────────────────────────────────────────────────────────────────
# Symbol matching
# ─────────────────────────────────────────────────────────────────────────────

def symbol_matches(expected: str, node_name: str) -> bool:
    """Does `node_name` refer to the API symbol `expected`?

    Three accepted forms, from strict to loose:
      1. the expected symbol appears inside the node name
         ("torch.compile" matches the node "torch.compile.compile")
      2. the node name is the unqualified tail of the expected symbol
         ("GradScaler" matches "torch.amp.GradScaler")
      3. the node is a qualified parent module of the expected symbol, and is
         itself specific enough to be informative (>= 2 dots)
         ("torch.utils.checkpoint" matches "torch.utils.checkpoint.checkpoint")
    """
    e = expected.lower().strip()
    n = node_name.lower().strip()
    if not n or not e:
        return False
    if e in n:
        return True
    if n == e or e.endswith("." + n):
        return True
    if n.count(".") >= 2 and e.startswith(n + "."):
        return True
    return False


def first_relevant_rank(expected: Sequence[str], names: Sequence[str]) -> int | None:
    """1-indexed rank of the first retrieved node matching any expected symbol."""
    for i, name in enumerate(names, start=1):
        if any(symbol_matches(e, name) for e in expected):
            return i
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval metrics
# ─────────────────────────────────────────────────────────────────────────────

def recall_at_k(expected: Sequence[str], names: Sequence[str], k: int) -> float:
    """Fraction of expected symbols that appear among the top-k retrieved nodes."""
    if not expected:
        return 0.0
    top = names[:k]
    found = sum(1 for e in expected if any(symbol_matches(e, n) for n in top))
    return found / len(expected)


def mrr(expected: Sequence[str], names: Sequence[str]) -> float:
    rank = first_relevant_rank(expected, names)
    return 0.0 if rank is None else 1.0 / rank


def ndcg_at_k(expected: Sequence[str], names: Sequence[str], k: int) -> float:
    """Binary-relevance nDCG. A node is relevant if it matches any expected symbol."""
    if not expected:
        return 0.0
    gains = [
        1.0 if any(symbol_matches(e, n) for e in expected) else 0.0
        for n in names[:k]
    ]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def graph_covers(expected: Sequence[str], all_node_names: Sequence[str]) -> float:
    """Ceiling on recall: fraction of expected symbols present anywhere in the graph.

    Retrieval cannot be blamed for a symbol the corpus never captured, so this is
    reported alongside recall rather than folded into it.
    """
    if not expected:
        return 0.0
    return sum(
        1 for e in expected if any(symbol_matches(e, n) for n in all_node_names)
    ) / len(expected)


# ─────────────────────────────────────────────────────────────────────────────
# Code-level metrics (reviewer request: compilation / execution accuracy)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CodeOutcome:
    parses: bool = False
    imports_resolve: bool = False
    executes: bool = False
    detail: str = ""

    @property
    def compiles(self) -> bool:
        """'Compilation success' for Python: parses AND every import is installable."""
        return self.parses and self.imports_resolve


def check_compiles(code: str) -> CodeOutcome:
    out = CodeOutcome()
    if not code.strip():
        out.detail = "empty code block"
        return out
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        out.detail = f"SyntaxError line {e.lineno}: {e.msg}"
        return out
    out.parses = True

    missing: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if importlib.util.find_spec(a.name.split(".")[0]) is None:
                    missing.append(a.name)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if importlib.util.find_spec(node.module.split(".")[0]) is None:
                missing.append(node.module)
    if missing:
        out.detail = "unresolvable imports: " + ", ".join(sorted(set(missing)))
        return out
    out.imports_resolve = True
    out.detail = "compiles"
    return out


def check_executes(code: str, timeout_sec: int = 60) -> CodeOutcome:
    """Run the snippet in a subprocess and report whether it completes cleanly.

    This EXECUTES model-generated code. The runner keeps it behind an explicit
    --allow-exec flag; do not call it on untrusted output without a sandbox.
    """
    out = check_compiles(code)
    if not out.compiles:
        return out
    path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix="_exec.py", delete=False, encoding="utf-8"
        ) as f:
            f.write(code)
            path = f.name
        env = dict(os.environ)
        env.setdefault("CUDA_VISIBLE_DEVICES", "")   # force the CPU path
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, timeout=timeout_sec, env=env,
        )
        out.executes = proc.returncode == 0
        if not out.executes:
            tail = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
            out.detail = tail[-1][:200] if tail else f"exit {proc.returncode}"
        else:
            out.detail = "executed"
    except subprocess.TimeoutExpired:
        out.detail = f"timeout after {timeout_sec}s"
    except Exception as e:                                    # noqa: BLE001
        out.detail = f"{type(e).__name__}: {e}"
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Interval:
    mean: float
    lo: float
    hi: float
    n: int = 0

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.lo:.3f}, {self.hi:.3f}]"


def bootstrap_ci(
    values: Sequence[float], resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> Interval:
    """Percentile bootstrap confidence interval for the mean."""
    vals = list(values)
    if not vals:
        return Interval(0.0, 0.0, 0.0, 0)
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return Interval(mean, mean, mean, 1)
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(resamples):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * resamples)]
    hi = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return Interval(mean, lo, hi, n)


def paired_bootstrap_p(
    a: Sequence[float], b: Sequence[float], resamples: int = 10_000, seed: int = 0
) -> float:
    """Two-sided p-value that paired samples a and b have the same mean.

    Resamples query indices with replacement, preserving the pairing, and reports
    the fraction of resamples in which the observed difference changes sign.
    """
    if len(a) != len(b) or not a:
        return float("nan")
    diffs = [x - y for x, y in zip(a, b)]
    observed = sum(diffs) / len(diffs)
    if observed == 0:
        return 1.0
    rng = random.Random(seed)
    n = len(diffs)
    crossings = 0
    for _ in range(resamples):
        m = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        if (m <= 0) if observed > 0 else (m >= 0):
            crossings += 1
    return min(1.0, 2.0 * crossings / resamples)


def wilcoxon_signed_rank_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value via the normal approximation.

    Implemented directly so the benchmark keeps its numpy-only dependency set.
    Ties are dropped, as in the standard test; with fewer than 6 non-tied pairs
    the normal approximation is unreliable and nan is returned.
    """
    diffs = [x - y for x, y in zip(a, b) if x != y]
    n = len(diffs)
    if n < 6:
        return float("nan")
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    w_plus = sum(r for d, r in zip(diffs, ranks) if d > 0)
    mean_w = n * (n + 1) / 4
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    if std_w == 0:
        return float("nan")
    z = (w_plus - mean_w) / std_w
    return math.erfc(abs(z) / math.sqrt(2))
