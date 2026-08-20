"""
retrievers.py — Retrieval strategies for the ablation study
===========================================================
Every benchmark system is "the same pipeline with a different retriever", so
each strategy exposes one method:

    retrieve(query, top_k, seed) -> list[Node]

That uniformity is the point: it lets `Pipeline` score all systems through the
identical path, which is what the reviewers' baseline comparison requires.

    A_standalone  NullRetriever      no context (the standalone-LLM baseline)
    B_gnn         GNNRetriever       trained HGT decoder (the proposed system)
    C_lexical     LexicalRetriever   keyword search over the graph
    D_random      RandomRetriever    seeded random nodes (chance control)
    E_bm25        BM25Retriever      BM25 over node text, graph structure ignored

C exists to answer "does the GNN beat plain lexical retrieval?", D answers
"does it beat chance / does any context help?", and E isolates the contribution
of the *graph* by ranking the same nodes without using edges at all.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Optional, Protocol

from src.config import BM25_B, BM25_K1, SEED_K, EXPANSION_HOPS
from src.graph_loader import CsvGraph, Node


# ─────────────────────────────────────────────────────────────────────
#  Shared tokenisation
# ─────────────────────────────────────────────────────────────────────

_SPLIT = re.compile(r"[^A-Za-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

STOPWORDS = frozenset({
    "a", "an", "the", "for", "with", "and", "or", "to", "in", "of", "is",
    "how", "do", "show", "write", "using", "use", "script", "code", "that",
    "this", "it", "be", "on", "at", "by", "from", "as", "we", "you",
})


def tokenize(text: str) -> list[str]:
    """Split identifier-ish text into lowercase word tokens.

    `torch.nn.functional.scaled_dot_product_attention` and `scaledDotProduct`
    both need to decompose into their parts, otherwise BM25 can never match a
    natural-language query against an API name.
    """
    out: list[str] = []
    for chunk in _SPLIT.split(text or ""):
        if not chunk:
            continue
        for piece in _CAMEL.split(chunk):
            piece = piece.lower()
            if piece and piece not in STOPWORDS and len(piece) > 1:
                out.append(piece)
    return out


def node_text(node: Node) -> str:
    return f"{node.label} {node.name} {node.url}"


# ─────────────────────────────────────────────────────────────────────
#  Strategy protocol
# ─────────────────────────────────────────────────────────────────────

class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        ...


# ─────────────────────────────────────────────────────────────────────
#  A — no retrieval
# ─────────────────────────────────────────────────────────────────────

class NullRetriever:
    """System A: the standalone LLM. Retrieves nothing, by definition."""

    name = "A_standalone"

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        return []


# ─────────────────────────────────────────────────────────────────────
#  B — trained GNN decoder
# ─────────────────────────────────────────────────────────────────────

class GNNRetriever:
    """System B: the proposed system. Wraps the trained bilinear decoder.

    Adapts GNNQueryPredictor.predict_path()'s list[(node_id, score)] into the
    list[Node] every other strategy returns.
    """

    name = "B_gnn"

    def __init__(self, predictor, graph: CsvGraph) -> None:
        self.predictor = predictor
        self.graph = graph

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        path = self.predictor.predict_path(query, top_k=top_k, graph=self.graph)
        return [self.graph.nodes[nid] for nid, _ in path.nodes if nid in self.graph.nodes]


# ─────────────────────────────────────────────────────────────────────
#  C — lexical graph search
# ─────────────────────────────────────────────────────────────────────

class GNNIdfRetriever:
    """System F: the GNN with an IDF-weighted, subword-aware lexical boost.

    Identical to GNNRetriever except for how the lexical boost is computed. It
    exists as a separate system so B_gnn's published numbers stay reproducible
    and the improvement can be reported as a clean single-factor ablation.
    """

    name = "F_gnn_idf"

    def __init__(self, predictor, graph: CsvGraph) -> None:
        self.predictor = predictor
        self.graph = graph

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        path = self.predictor.predict_path(
            query, top_k=top_k, graph=self.graph, lexical_mode="idf"
        )
        return [self.graph.nodes[nid] for nid, _ in path.nodes if nid in self.graph.nodes]


class LexicalRetriever:
    """System C: the lexical RAG baseline the reviewers asked to see.

    This wraps the *existing* GraphRetriever in src/helpers.py — seed selection,
    multi-hop expansion and relation-weighted ranking were already implemented
    (and already used by research_pipeline.step5_ablation_study); they had simply
    never been wired into the headline benchmark. No new retrieval logic here.
    """

    name = "C_lexical"

    def __init__(self, graph: CsvGraph, mode: str = "detective", ranking_profile: str = "balanced") -> None:
        from src.helpers import GraphRetriever  # local: avoids a circular import

        self.graph = graph
        self.inner = GraphRetriever(graph)
        self.mode = mode
        self.ranking_profile = ranking_profile

    # Over-fetch before filtering: GraphRetriever._rank_nodes returns every node
    # reached by the graph walk, including nodes with an empty `name`. Truncating
    # to top_k first fills the prompt with blanks and would hand us an unfairly
    # weak baseline — exactly the strawman the reviewers are asking us to avoid.
    OVERFETCH = 8

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        ctx = self.inner.retrieve(
            query,
            mode=self.mode,
            top_k=max(top_k * self.OVERFETCH, 64),
            ranking_profile=self.ranking_profile,
        )
        named = [n for n in ctx.nodes if n.name.strip()]
        return named[:top_k]


# ─────────────────────────────────────────────────────────────────────
#  D — chance control
# ─────────────────────────────────────────────────────────────────────

class RandomRetriever:
    """System D: retrieve random nodes.

    The null control. If System B does not clearly beat this, the measured gain
    is "the prompt got longer", not "the GNN found the right APIs". Seeded per
    (query, seed) so any reported run is reproducible.
    """

    name = "D_random"

    def __init__(self, graph: CsvGraph) -> None:
        self.graph = graph
        # Restrict to named nodes: unnamed ones carry no usable signal and would
        # make the control weaker than it should be.
        self.pool = [n for n in graph.nodes.values() if n.name.strip()]

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        rng = random.Random(f"{query}|{seed}")
        k = min(top_k, len(self.pool))
        return rng.sample(self.pool, k) if k else []


# ─────────────────────────────────────────────────────────────────────
#  E — BM25 over node text
# ─────────────────────────────────────────────────────────────────────

class BM25Retriever:
    """System E: Okapi BM25 over node text, ignoring graph structure entirely.

    Implemented directly (~40 lines) rather than pulling in `rank_bm25`: it adds
    no dependency, and every constant is visible for the paper's methods section.

    Contrast with System C: both are lexical, but C walks edges and weights by
    relation type while E only ranks node text. B vs E therefore isolates the
    value of the learned embedding, and C vs E isolates the value of structure.
    """

    name = "E_bm25"

    def __init__(self, graph: CsvGraph, k1: float = BM25_K1, b: float = BM25_B) -> None:
        self.graph = graph
        self.k1 = k1
        self.b = b

        self.nodes = [n for n in graph.nodes.values() if n.name.strip()]
        self.docs = [tokenize(node_text(n)) for n in self.nodes]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0

        self.tf: list[Counter] = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        n_docs = max(1, len(self.docs))
        # Robertson/Sparck-Jones idf with the +1 smoothing that keeps it positive.
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def retrieve(self, query: str, top_k: int = 10, seed: Optional[int] = None) -> list[Node]:
        q_terms = [t for t in tokenize(query) if t in self.idf]
        if not q_terms:
            return []
        scores: list[tuple[float, int]] = []
        for i, tf in enumerate(self.tf):
            dl = self.doc_len[i]
            norm = self.k1 * (1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 0.0))
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f:
                    s += self.idf[term] * (f * (self.k1 + 1)) / (f + norm)
            if s > 0:
                scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))  # id tie-break keeps it deterministic
        return [self.nodes[i] for _, i in scores[:top_k]]


# ─────────────────────────────────────────────────────────────────────
#  Registry
# ─────────────────────────────────────────────────────────────────────

def build_retrievers(graph: CsvGraph, predictor) -> dict[str, Retriever]:
    """Instantiate every system's retriever against one shared graph."""
    return {
        r.name: r
        for r in (
            NullRetriever(),
            GNNRetriever(predictor, graph),
            LexicalRetriever(graph),
            RandomRetriever(graph),
            BM25Retriever(graph),
            GNNIdfRetriever(predictor, graph),
        )
    }
