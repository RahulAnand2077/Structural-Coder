from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from src.integration_pipeline.graph_loader import CsvGraph, Edge, Node


@dataclass
class RetrievedContext:
    query: str
    seed_nodes: list[str]
    nodes: list[Node]
    edges: list[Edge]


class GraphRAGRetriever:
    """Hybrid retriever: GNN embedding similarity + global lexical search + graph expansion."""

    # Words too generic to discriminate between 24K nodes
    STOPWORDS = {
        "torch", "pytorch", "python", "write", "create", "implement", "using",
        "with", "from", "script", "code", "how", "the", "for", "that", "this",
        "show", "use", "model", "module", "function", "class", "method",
        "import", "setup", "define", "build", "make", "get", "set", "run",
        "example", "simple", "basic", "custom", "specific", "apply", "add",
    }

    # Lexical evidence is weighted by WHERE the match occurs: a hit in a node's
    # symbol name versus a hit in its documentation URL.
    #
    # Downweighting URL evidence looks obviously right -- it raises the callable
    # share of the prompt from 42% to 74% -- but it costs more than it buys.
    # Sweeping W_URL_HIT over the 45 core benchmark queries:
    #
    #   W_URL   recall@5  recall@20    MRR   nDCG@10   callable
    #     0.5      0.122      0.196  0.153     0.255      0.747
    #     1.0      0.144      0.296  0.186     0.290      0.724
    #     1.5      0.222      0.285  0.210     0.355      0.596
    #     2.0      0.278      0.385  0.264     0.421      0.418   <- default
    #     2.5      0.289      0.396  0.274     0.446      0.200
    #     3.0      0.278      0.396  0.272     0.440      0.173
    #
    # Retrieval quality is flat above 2.0 while callable share falls steeply, so
    # 2.0 sits at the knee. The reason URL evidence matters so much is that the
    # corpus holds only 677 callable API nodes; most expected symbols are
    # reachable only through their documentation pages. Reproduce with
    # `python benchmark/sweep_url_weight.py`.
    W_NAME_HIT = 2.0
    W_URL_HIT = 2.0

    # Weight on semantic similarity between the query and node text, when a text
    # channel is supplied. Zero disables it, restoring lexical-only behaviour.
    W_TEXT = 4.0
    # Semantic anchors added alongside the lexical ones in phase 1.
    SEMANTIC_SEEDS = 4

    # Fuse channels by reciprocal rank instead of by weighted sum. RRF is scale
    # free, so channels with incomparable score distributions (cosine, token
    # counts, degree) combine without hand-tuned weights.
    USE_RRF = False
    RRF_K = 60.0

    def __init__(
        self,
        graph: CsvGraph,
        node_ids: list[int],
        embeddings: torch.Tensor,
        text_embeddings: torch.Tensor | None = None,
        text_node_ids: list[int] | None = None,
        query_encoder=None,
    ) -> None:
        self.graph = graph
        self.node_ids = node_ids
        # L2-normalize vectors for dot-product = cosine similarity
        self.embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        self.id_to_index = {nid: i for i, nid in enumerate(node_ids)}

        # Optional semantic channel. The GNN vectors encode graph position, so a
        # query cannot be compared against them; these encode node *text* and can.
        self.text_embeddings = None
        self.query_encoder = query_encoder
        if text_embeddings is not None and text_node_ids is not None and query_encoder is not None:
            # Some encoders return fp16 on MPS; normalise dtype so mv() agrees.
            self.text_embeddings = torch.nn.functional.normalize(
                text_embeddings.to(torch.float32), p=2, dim=1)
            self.text_id_to_index = {nid: i for i, nid in enumerate(text_node_ids)}
            self.text_node_ids = text_node_ids

    def _text_scores(self, query: str) -> torch.Tensor | None:
        """Cosine similarity between the encoded query and every node's text."""
        if self.text_embeddings is None:
            return None
        q = self.query_encoder.encode([query], convert_to_tensor=True,
                                      normalize_embeddings=True)
        return torch.mv(self.text_embeddings, q[0].detach().cpu().to(torch.float32))

    # ------------------------------------------------------------------ #
    #  PUBLIC API                                                         #
    # ------------------------------------------------------------------ #

    def retrieve(self, query: str, top_k: int = 20, seed_k: int = 4, expansion_hops: int = 1) -> RetrievedContext:
        query_tokens = self._clean_tokens(query)

        # --- Phase 1: Text-Based Anchor Discovery ---
        # Topological embeddings do NOT contain English, they map Graph coordinates! 
        # We must use strict Lexical matching to find the initial entry points into the graph space.
        global_seeds = self._global_lexical_search(query_tokens, seed_k)

        # Semantic anchors: nodes whose text is close to the query even when they
        # share no tokens with it. This is what lexical anchoring cannot reach.
        text_scores = self._text_scores(query)
        if text_scores is not None:
            k = min(self.SEMANTIC_SEEDS, text_scores.numel())
            for idx in torch.topk(text_scores, k=k).indices.tolist():
                nid = self.text_node_ids[idx]
                if nid not in global_seeds:
                    global_seeds.append(nid)
        
        # Determine aggregate Topological Neighborhood Score
        # Average the vectors of the Anchor nodes to pull the structural center of the query
        gnn_scores = torch.zeros(self.embeddings.size(0), dtype=torch.float32)
        valid_anchors = 0
        for nid in global_seeds:
            if nid in self.id_to_index:
                anchor_idx = self.id_to_index[nid]
                anchor_vec = self.embeddings[anchor_idx]
                gnn_scores += torch.mv(self.embeddings, anchor_vec)
                valid_anchors += 1
                
        if valid_anchors > 0:
            gnn_scores = gnn_scores / valid_anchors
            
        # Optional: Grab Top-K structurally closest nodes to our Anchors
        # This allows Graph-RAG to find nodes that share NO text tokens with the query but share many edges!
        topological_nids = []
        if valid_anchors > 0:
            gnn_top_idx = torch.topk(gnn_scores, k=min(20, gnn_scores.numel())).indices.tolist()
            topological_nids = [self.node_ids[idx] for idx in gnn_top_idx]

        seed_ids = global_seeds[:seed_k]
        if not seed_ids:
            seed_ids = [self.node_ids[0]] if self.node_ids else []

        # --- Phase 2: 1-hop graph expansion ---
        collected_nids: set[int] = set(seed_ids + topological_nids)
        collected_edges: dict[tuple[int, int, str], Edge] = {}

        frontier = set(seed_ids)
        for _ in range(max(1, expansion_hops)):
            next_frontier: set[int] = set()
            for nid in list(frontier):
                for edge in self.graph.adj.get(nid, []):
                    collected_edges[(edge.source, edge.target, edge.relation)] = edge
                    collected_nids.add(edge.target)
                    next_frontier.add(edge.target)
                for edge in self.graph.rev_adj.get(nid, []):
                    collected_edges[(edge.source, edge.target, edge.relation)] = edge
                    collected_nids.add(edge.source)
                    next_frontier.add(edge.source)
            frontier = next_frontier

        # Ensure global anchors are strictly preserved at the top of context availability
        for nid in global_seeds:
            collected_nids.add(nid)
        
        # Also inject broader lexical matches to ensure named API nodes always appear
        # even when topological neighbors are all unnamed endpoint pages
        broad_lexical = self._global_lexical_search(query_tokens, max(top_k, 10))
        for nid in broad_lexical:
            collected_nids.add(nid)

        # --- Phase 3: Hybrid rank + select ---
        # Ranks all context combining Text Matches + Structural Proximity
        rank_fn = self._rrf_rank if self.USE_RRF else self._hybrid_rank
        ranked = rank_fn(query_tokens, collected_nids, gnn_scores, text_scores)
        selected_ids = [nid for nid, _ in ranked[:max(1, top_k)]]
        selected_nodes = [self.graph.nodes[nid] for nid in selected_ids if nid in self.graph.nodes]

        # Build seed display names (extract from URL if name is empty)
        seed_names = []
        for nid in seed_ids:
            node = self.graph.nodes.get(nid)
            if node is None:
                continue
            display = node.name.strip() or self._name_from_url(node.url)
            if display:
                seed_names.append(display)

        if not seed_names:
            seed_names = [self._node_display_name(n) for n in selected_nodes if self._node_display_name(n)][:seed_k]

        return RetrievedContext(
            query=query,
            seed_nodes=seed_names,
            nodes=selected_nodes,
            edges=list(collected_edges.values()),
        )

    # ------------------------------------------------------------------ #
    #  HYBRID RANKING                                                     #
    # ------------------------------------------------------------------ #

    def _hybrid_rank(self, query_tokens: set[str], node_ids: set[int], gnn_scores: torch.Tensor,
                     text_scores: torch.Tensor | None = None) -> list[tuple[int, float]]:
        ranked: list[tuple[int, float]] = []
        for nid in node_ids:
            if nid not in self.graph.nodes:
                continue
            node = self.graph.nodes[nid]
            lexical = self._lexical_score(query_tokens, node)
            degree = float(len(self.graph.adj.get(nid, [])) + len(self.graph.rev_adj.get(nid, [])))

            # GNN score (may be 0 for nodes not in the embedding index)
            gnn_val = 0.0
            if nid in self.id_to_index:
                gnn_val = float(gnn_scores[self.id_to_index[nid]])

            # Topological Score bounds topological neighborhood clusters efficiently
            score = 1.0 * gnn_val + lexical + 0.05 * min(20.0, degree)
            if text_scores is not None and nid in self.text_id_to_index:
                score += self.W_TEXT * float(text_scores[self.text_id_to_index[nid]])
            # Strongly prefer callable APIs (Class/Function/Method) over doc endpoints
            lbl = (node.label or "").lower()
            if lbl in ("api_class", "api_function", "api_method"):
                score += 1.0  # Strong boost for importable APIs
            elif lbl == "pytorchconcept":
                score += 0.3
            elif lbl == "api_endpoint":
                score -= 0.5  # Demote URL-only doc pages
            if node.name.strip():
                score += 0.5  # Prefer nodes with actual names
            ranked.append((nid, score))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def _rrf_rank(self, query_tokens: set[str], node_ids: set[int],
                  gnn_scores: torch.Tensor,
                  text_scores: torch.Tensor | None) -> list[tuple[int, float]]:
        """Reciprocal rank fusion over the retrieval channels."""
        ids = [n for n in node_ids if n in self.graph.nodes]
        if not ids:
            return []

        channels: list[list[float]] = []
        channels.append([self._lexical_score(query_tokens, self.graph.nodes[n]) for n in ids])
        channels.append([float(gnn_scores[self.id_to_index[n]]) if n in self.id_to_index else 0.0
                         for n in ids])
        channels.append([float(len(self.graph.adj.get(n, [])) + len(self.graph.rev_adj.get(n, [])))
                         for n in ids])
        if text_scores is not None:
            channels.append([float(text_scores[self.text_id_to_index[n]])
                             if n in self.text_id_to_index else 0.0 for n in ids])

        fused = [0.0] * len(ids)
        for values in channels:
            order = sorted(range(len(ids)), key=lambda i: values[i], reverse=True)
            for rank, i in enumerate(order, start=1):
                fused[i] += 1.0 / (self.RRF_K + rank)

        # The type prior stays additive: it encodes a preference over node kinds
        # rather than a ranking channel, and has no meaningful rank of its own.
        for i, n in enumerate(ids):
            lbl = (self.graph.nodes[n].label or "").lower()
            if lbl in ("api_class", "api_function", "api_method"):
                fused[i] += 1.0 / self.RRF_K
            elif lbl == "api_endpoint":
                fused[i] -= 0.5 / self.RRF_K

        ranked = sorted(zip(ids, fused), key=lambda x: x[1], reverse=True)
        return ranked



    def _global_lexical_search(self, query_tokens: set[str], k: int) -> list[int]:
        """Brute-force search ALL 24K nodes by token overlap. Fast (~20ms)."""
        if not query_tokens:
            return []
        scored: list[tuple[float, int]] = []
        for nid, node in self.graph.nodes.items():
            hits = self._lexical_score(query_tokens, node)
            if hits == 0:
                continue
            degree = float(len(self.graph.adj.get(nid, [])) + len(self.graph.rev_adj.get(nid, [])))
            name_bonus = 0.5 if node.name.strip() else 0.0
            api_bonus = 0.5 if self._is_api_like(node.label) else 0.0
            score = hits + 0.04 * min(25.0, degree) + name_bonus + api_bonus
            scored.append((score, nid))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [nid for _, nid in scored[:max(1, k)]]

    # ------------------------------------------------------------------ #
    #  UTILITIES                                                          #
    # ------------------------------------------------------------------ #

    def _clean_tokens(self, text: str) -> set[str]:
        return {
            t.lower() for t in text.replace('.', ' ').replace('_', ' ').split()
            if len(t.strip()) > 2 and t.lower() not in self.STOPWORDS
        }

    @staticmethod
    def _normalise(text: str) -> str:
        return text.lower().replace('.', ' ').replace('_', ' ').replace('/', ' ')

    @classmethod
    def _name_text(cls, node: Node) -> str:
        """Symbol-bearing fields only: the strong lexical channel."""
        return cls._normalise(f"{node.label} {node.name}")

    @classmethod
    def _url_text(cls, node: Node) -> str:
        """Documentation URL: the weak lexical channel."""
        return cls._normalise(node.url)

    @classmethod
    def _searchable_text(cls, node: Node) -> str:
        """All fields combined. Retained for callers that want a single string."""
        return cls._normalise(f"{node.label} {node.name} {node.url}")

    @classmethod
    def _lexical_score(cls, query_tokens: set[str], node: Node) -> float:
        """Weighted token overlap, counting name hits above URL hits."""
        if not query_tokens:
            return 0.0
        name_text, url_text = cls._name_text(node), cls._url_text(node)
        score = 0.0
        for t in query_tokens:
            if t in name_text:
                score += cls.W_NAME_HIT
            elif t in url_text:          # URL only counts when the name misses
                score += cls.W_URL_HIT
        return score

    @staticmethod
    def _name_from_url(url: str) -> str:
        """Extract a human-readable name from a PyTorch docs URL."""
        if not url:
            return ""
        # e.g. ".../torch.compiler_dynamic_shapes.html" -> "torch.compiler_dynamic_shapes"
        match = re.search(r'/([^/]+?)\.html$', url)
        if match:
            raw = match.group(1)
            # Clean up: "torch.nn.MultiheadAttention" or "torch.compiler_dynamic_shapes"
            if raw.startswith("torch"):
                return raw.replace('_', '.')
            return raw
        return ""


    @staticmethod
    def _node_display_name(node: Node) -> str:
        name = node.name.strip()
        if name:
            return name
        if node.url:
            match = re.search(r'/([^/]+?)\.html$', node.url)
            if match:
                return match.group(1)
        return ""

    @staticmethod
    def _is_api_like(label: str) -> bool:
        label_l = (label or "").lower()
        return label_l.startswith("api_") or "pytorchconcept" in label_l
