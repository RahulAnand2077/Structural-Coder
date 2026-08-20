"""Tests for the Graph-RAG retrieval, encoding and validation stack.

Run:  python -m pytest tests/ -v

These exercise the API as it exists. The previous suite targeted a homogeneous
encoder (`data.x`, `_sample_negative_pairs`, `RankingWeights`,
`src.graph_rag.graph_loader`) that was replaced by the heterogeneous rewrite;
every test in it failed at import, so none of them had run in a long time.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest
import torch

from src.graph_rag.gnn_encoder import (
    HeteroGraphEncoder,
    LowRankBilinearDecoder,
    _hashed_text_features,
    build_graph_tensor_data,
    edge_type_to_key,
    load_embeddings,
    load_embeddings_from_jsonl,
    sample_hard_negative_edges,
    save_embeddings,
    train_gnn_embeddings,
)
from src.graph_rag.retriever import GraphRAGRetriever
from src.integration_pipeline.graph_loader import CsvGraph
from src.integration_pipeline.validator import ActiveValidator


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture()
def tiny_csv(tmp_path: Path) -> tuple[Path, Path]:
    nodes, edges = tmp_path / "nodes.csv", tmp_path / "edges.csv"
    with nodes.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Id", "Label", "Name", "URL"])
        w.writeheader()
        w.writerows([
            {"Id": "0", "Label": "API_Function", "Name": "torch.compile",     "URL": "https://pytorch.org/compile.html"},
            {"Id": "1", "Label": "API_Class",    "Name": "torch.nn.Linear",   "URL": "https://pytorch.org/linear.html"},
            {"Id": "2", "Label": "PyTorchConcept","Name": "Transformer",      "URL": "https://pytorch.org/tf.html"},
            {"Id": "3", "Label": "API_Endpoint", "Name": "",                  "URL": "https://pytorch.org/guide.html"},
            {"Id": "4", "Label": "API_Method",   "Name": "torch.optim.Adam.step", "URL": ""},
        ])
    with edges.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["Source", "Target", "Type"])
        w.writeheader()
        w.writerows([
            {"Source": "0", "Target": "1", "Type": "CALLS"},
            {"Source": "1", "Target": "2", "Type": "IMPLEMENTS"},
            {"Source": "2", "Target": "3", "Type": "EXPLAINS"},
            {"Source": "3", "Target": "4", "Type": "CONTAINS"},
        ])
    return nodes, edges


@pytest.fixture()
def tiny_graph(tiny_csv) -> CsvGraph:
    g = CsvGraph(*tiny_csv)
    g.load()
    return g


# --------------------------------------------------------------------------- #
# Feature hashing
# --------------------------------------------------------------------------- #

class TestFeatureHashing:
    def test_normalised(self):
        v = _hashed_text_features("compile safe transformer", 128)
        assert v.shape == (128,)
        assert torch.isclose(torch.norm(v), torch.tensor(1.0), atol=1e-5)

    def test_empty_string_is_zero(self):
        assert torch.norm(_hashed_text_features("", 64)).item() == 0.0

    def test_deterministic(self):
        assert torch.equal(
            _hashed_text_features("torch linear", 128),
            _hashed_text_features("torch linear", 128),
        )

    def test_distinct_inputs_differ(self):
        assert not torch.equal(
            _hashed_text_features("compile", 128),
            _hashed_text_features("optimizer", 128),
        )


# --------------------------------------------------------------------------- #
# Graph loading and tensor construction
# --------------------------------------------------------------------------- #

class TestGraphLoader:
    def test_loads_nodes_and_edges(self, tiny_graph: CsvGraph):
        assert len(tiny_graph.nodes) == 5
        assert len(tiny_graph.edges) == 4

    def test_adjacency_is_bidirectional(self, tiny_graph: CsvGraph):
        assert tiny_graph.adj[0][0].target == 1
        assert tiny_graph.rev_adj[1][0].source == 0

    def test_one_hop_includes_seed(self, tiny_graph: CsvGraph):
        nodes, _ = tiny_graph.one_hop(1)
        assert {n.id for n in nodes} == {0, 1, 2}


class TestTensorData:
    def test_groups_by_label(self, tiny_csv):
        data = build_graph_tensor_data(*tiny_csv, feature_dim=32, allow_csv_training=True)
        assert len(data.node_ids) == 5
        assert set(data.hetero_to_id) == {
            "API_Function", "API_Class", "PyTorchConcept", "API_Endpoint", "API_Method"
        }

    def test_adds_reverse_relations(self, tiny_csv):
        data = build_graph_tensor_data(*tiny_csv, feature_dim=32, allow_csv_training=True)
        rels = {et[1] for et in data.hetero_data.metadata()[1]}
        assert "CALLS" in rels and "rev_CALLS" in rels


# --------------------------------------------------------------------------- #
# Negative sampling
# --------------------------------------------------------------------------- #

class TestNegativeSampling:
    def test_excludes_true_positives(self):
        pos = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        pos_set = set(zip(pos[0].tolist(), pos[1].tolist()))
        neg = sample_hard_negative_edges(pos, num_dst_nodes=8, num_samples=20)
        for pair in zip(neg[0].tolist(), neg[1].tolist()):
            assert pair not in pos_set

    def test_empty_input_yields_empty(self):
        empty = torch.empty((2, 0), dtype=torch.long)
        assert sample_hard_negative_edges(empty, 5, 10).size(1) == 0


# --------------------------------------------------------------------------- #
# Encoder and decoder
# --------------------------------------------------------------------------- #

class TestEncoder:
    def test_edge_type_key_roundtrip(self):
        assert edge_type_to_key(("A", "REL", "B")) == "A__REL__B"

    def test_forward_shapes(self, tiny_csv):
        data = build_graph_tensor_data(*tiny_csv, feature_dim=32, allow_csv_training=True)
        meta = data.hetero_data.metadata()
        enc = HeteroGraphEncoder(metadata=meta, in_channels=32, hidden_channels=16, out_channels=8)
        z = enc(data.hetero_data.x_dict, data.hetero_data.edge_index_dict)
        for nt, t in z.items():
            assert t.size(1) == 8, nt

    def test_decoder_scores_one_per_edge(self, tiny_csv):
        data = build_graph_tensor_data(*tiny_csv, feature_dim=32, allow_csv_training=True)
        et = ("API_Function", "CALLS", "API_Class")
        dec = LowRankBilinearDecoder(edge_types=[et], embedding_dim=8, rank=4)
        z = {"API_Function": torch.randn(1, 8), "API_Class": torch.randn(1, 8)}
        ei = torch.tensor([[0], [0]], dtype=torch.long)
        assert dec(z, et, ei).shape == (1,)

    def test_training_produces_normalised_embeddings(self, tiny_csv):
        data = build_graph_tensor_data(*tiny_csv, feature_dim=32, allow_csv_training=True)
        _, z = train_gnn_embeddings(data, hidden_dim=16, out_dim=8, epochs=2)
        assert z.shape == (5, 8)
        norms = torch.norm(z, dim=1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


# --------------------------------------------------------------------------- #
# Cache persistence
# --------------------------------------------------------------------------- #

class TestEmbeddingCache:
    def test_json_roundtrip(self, tmp_path: Path):
        emb = torch.randn(3, 8)
        save_embeddings(tmp_path / "c.json", [1, 2, 3], emb)
        ids, loaded = load_embeddings(tmp_path / "c.json")
        assert ids == [1, 2, 3]
        assert torch.allclose(loaded, emb, atol=1e-6)

    def test_jsonl_roundtrip_preserves_display_names(self, tmp_path: Path):
        """Regression: a .jsonl path used to receive the flat JSON payload, which
        the loader then rejected with KeyError('element_id')."""
        emb = torch.randn(3, 8)
        save_embeddings(tmp_path / "c.jsonl", [1, 2, 3], emb, {2: "torch.nn.Module"})
        ids, loaded, names = load_embeddings_from_jsonl(tmp_path / "c.jsonl")
        assert ids == [1, 2, 3]
        assert torch.allclose(loaded, emb, atol=1e-6)
        assert names == {2: "torch.nn.Module"}


# --------------------------------------------------------------------------- #
# Retriever
# --------------------------------------------------------------------------- #

class TestRetriever:
    def _retriever(self, graph: CsvGraph, csv_paths) -> GraphRAGRetriever:
        data = build_graph_tensor_data(*csv_paths, feature_dim=32, allow_csv_training=True)
        _, emb = train_gnn_embeddings(data, hidden_dim=16, out_dim=8, epochs=2)
        return GraphRAGRetriever(graph=graph, node_ids=data.node_ids, embeddings=emb)

    def test_returns_context(self, tiny_graph, tiny_csv):
        ctx = self._retriever(tiny_graph, tiny_csv).retrieve("compile", top_k=3, seed_k=2)
        assert ctx.query == "compile"
        assert 0 < len(ctx.nodes) <= 3
        assert isinstance(ctx.seed_nodes, list)

    def test_lexical_match_surfaces(self, tiny_graph, tiny_csv):
        ctx = self._retriever(tiny_graph, tiny_csv).retrieve("compile", top_k=5, seed_k=2)
        assert any("compile" in n.name.lower() for n in ctx.nodes)

    def test_stopwords_dropped(self, tiny_graph, tiny_csv):
        toks = self._retriever(tiny_graph, tiny_csv)._clean_tokens(
            "write torch code for the transformer"
        )
        assert "torch" not in toks and "write" not in toks
        assert "transformer" in toks

    def test_name_derived_from_url(self):
        assert GraphRAGRetriever._name_from_url(
            "https://pytorch.org/docs/torch.compiler_dynamic_shapes.html"
        ) == "torch.compiler.dynamic.shapes"


# --------------------------------------------------------------------------- #
# Validator — the regressions fixed on this branch
# --------------------------------------------------------------------------- #

class TestValidatorNameResolution:
    """Each of these failed C0 before the binding-form fix."""

    @pytest.mark.parametrize("code", [
        "import torch\nfor xb, yb in [(1, 2)]:\n    z = xb + yb\n",          # tuple for-target
        "import torch\ntry:\n    x = 1\nexcept ValueError as e:\n    y = e\n",  # except-as
        "xs = [i * 2 for i in range(3)]\n",                                   # comprehension
        "a, b = 1, 2\nc = a + b\n",                                           # tuple unpack
        "f = lambda z: z + 1\nr = f(2)\n",                                    # lambda arg
        "import torch\nif __name__ == '__main__':\n    x = torch.randn(2)\n", # module dunder
        "d = {}\nfor k, (v1, v2) in d.items():\n    pass\n",                  # nested target
        "head, *rest = [1, 2, 3]\nz = head\n",                                # starred target
    ])
    def test_accepts_valid_bindings(self, code):
        c0 = ActiveValidator()._c0(code)
        assert c0.passed, c0.details

    def test_still_flags_genuine_unresolved_name(self):
        c0 = ActiveValidator()._c0("y = undefined_symbol + 1\n")
        assert not c0.passed
        assert "undefined_symbol" in c0.details

    def test_still_flags_syntax_error(self):
        assert not ActiveValidator()._c0("def broken(:\n    pass\n").passed


class TestValidatorCompileScope:
    def test_print_outside_compiled_region_is_fine(self):
        code = (
            "import torch\n"
            "import torch.nn as nn\n"
            "class Blk(nn.Module):\n"
            "    def forward(self, x):\n        return x * 2\n"
            "m = torch.compile(Blk())\n"
            "print('done')\n"
        )
        assert ActiveValidator._graph_break_patterns_in_compiled_scope(code) == ""

    def test_print_inside_compiled_region_is_flagged(self):
        code = (
            "import torch\n"
            "import torch.nn as nn\n"
            "class Blk(nn.Module):\n"
            "    def forward(self, x):\n        print(x)\n        return x * 2\n"
            "m = torch.compile(Blk())\n"
        )
        assert "print()" in ActiveValidator._graph_break_patterns_in_compiled_scope(code)

    def test_re_compile_is_not_a_torch_compile_claim(self):
        assert not ActiveValidator._has_compile_claim("import re\np = re.compile('x')\n")

    def test_torch_compile_is_a_claim(self):
        assert ActiveValidator._has_compile_claim("import torch\nm = torch.compile(f)\n")
