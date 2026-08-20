"""
metrics.py — Unbundled evaluation metrics
==========================================
Reviewer #2 asked for standard code-generation metrics (compilation success,
execution accuracy) rather than one custom scalar. The validator already
computed them — they were just averaged away inside `validity_score`. This
module reports them separately:

    compile_success    C0 passed — ast.parse + imports resolve + no unbound names
    execution_success  C5 passed — code ran in a subprocess without exception
                       or dynamo graph break
    validity           mean over scored checks, skips at half credit (legacy-comparable)
    validity_strict    same, but a skipped check counts as a failure

`evaluate()` runs the validator ONCE per answer and derives every metric from
that single report — the C5 subprocess probe costs ~2s, so re-validating per
metric would have tripled a 1250-generation sweep.

Caveat to state honestly in the paper: C5's harness only calls `run_once()` when
the generated code happens to define it. Otherwise it verifies that the module
executes at import time. "Execution success" means "ran without raising", not
"produced correct output".
"""

from __future__ import annotations

from typing import Optional

from src.config import TARGET_HARDWARE
from src.graph_loader import Node
from src.helpers import (
    compute_final_score,
    grounding_score,
    token_hit_score,
    validate_answer,
)

# Order matters for stable table columns.
SCORED_LEVELS = ("C0", "C1", "C2", "EXEC", "C5")
ALL_LEVELS = ("C0", "C1", "C2", "C3", "EXEC", "C5")


def _report_metrics(report) -> dict:
    """Derive per-check metrics from one ValidationReport."""
    if report is None:
        # No extractable code at all: everything fails, and we say so explicitly
        # rather than silently scoring 0 and losing the reason.
        base = {f"{lvl.lower()}_status": "no_code" for lvl in ALL_LEVELS}
        base.update(
            compile_success=0.0,
            execution_success=0.0,
            execution_timeout=0.0,
            graph_break_safe=0.0,
            c5_skipped=0.0,
            validity=0.0,
            validity_strict=0.0,
            has_code=0.0,
        )
        return base

    out = {f"{c.level.lower()}_status": c.status for c in report.checks}
    scored = report.scored_checks

    lenient = sum(1.0 if c.status == "pass" else 0.5 if c.status == "skipped" else 0.0 for c in scored)
    strict = sum(1.0 if c.status == "pass" else 0.0 for c in scored)
    n = max(1, len(scored))

    c0 = report.check("C0")
    c5 = report.check("C5")
    ex = report.check("EXEC")

    out.update(
        compile_success=1.0 if (c0 and c0.status == "pass") else 0.0,
        # Real execution (EXEC), not C5 — C5 auto-passes code it never ran.
        execution_success=1.0 if (ex and ex.status == "pass") else 0.0,
        execution_timeout=1.0 if (ex and ex.status == "skipped") else 0.0,
        graph_break_safe=1.0 if (c5 and c5.status == "pass") else 0.0,
        c5_skipped=1.0 if (c5 and c5.status == "skipped") else 0.0,
        validity=lenient / n,
        validity_strict=strict / n,
        has_code=1.0,
    )
    return out


def evaluate(
    query: str,
    answer: str,
    nodes: list[Node],
    target_hardware: str = TARGET_HARDWARE,
) -> dict:
    """Score one generated answer against the nodes that were retrieved for it.

    Applies the SAME formula to every system. A no-retrieval system (System A)
    genuinely scores retrieval=0 and grounding=0 because it retrieved nothing —
    that is a real property of the system, not a handicap imposed on it.

    Note this caps any no-retrieval system at 0.30 on `final_score`, since the
    composite assigns 40% to retrieval and 30% of the remainder to grounding.
    That is why `validity` (and its compile/execution components) is the primary
    endpoint and `final_score` is reported as a retrieval-aware secondary.
    """
    report = validate_answer(answer, target_hardware=target_hardware, query=query)
    m = _report_metrics(report)

    retrieval = token_hit_score(query, nodes) if nodes else 0.0
    grounding = grounding_score(answer, nodes, query=query) if nodes else 0.0

    m.update(
        retrieval=retrieval,
        grounding=grounding,
        final_score=compute_final_score(retrieval, grounding, m["validity"]),
        final_score_strict=compute_final_score(retrieval, grounding, m["validity_strict"]),
        n_retrieved=len(nodes),
    )
    return m


# Metrics that are means of per-query values, for the analysis tables.
PRIMARY_METRICS = ("compile_success", "execution_success", "validity", "validity_strict")
SECONDARY_METRICS = ("retrieval", "grounding", "final_score", "final_score_strict")
ALL_METRICS = PRIMARY_METRICS + SECONDARY_METRICS
