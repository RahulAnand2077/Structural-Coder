"""
Structural-Coder Configuration
===============================
Change the LLM model in ONE place here. Every module reads from this file.
"""

# ─── LLM Model ────────────────────────────────────────────────────────
# Change this single line to switch the entire system to a different model.
# Examples: "llama3.1:8b", "codellama:7b", "mistral:7b", "deepseek-coder:6.7b"
MODEL_NAME: str = "llama3.1:8b"

# ─── Retrieval ─────────────────────────────────────────────────────────
TOP_K: int = 20          # Max nodes retrieved per query
SEED_K: int = 4          # Number of lexical anchor seeds
EXPANSION_HOPS: int = 1  # Graph expansion depth
PROMPT_NODE_LIMIT: int = 5  # Max nodes injected into LLM prompt

# ─── Paths ─────────────────────────────────────────────────────────────
NODES_CSV: str = "data/nodes.csv"
EDGES_CSV: str = "data/edges.csv"
EMBEDDING_CACHE: str = "outputs/gnn_embeddings.jsonl"

# ─── GNN Training ─────────────────────────────────────────────────────
HIDDEN_DIM: int = 128
OUT_DIM: int = 96
EPOCHS: int = 20

# ─── Evaluation ────────────────────────────────────────────────────────
TARGET_HARDWARE: str = "H100"
RETRIEVAL_WEIGHT: float = 0.4
GENERATION_WEIGHT: float = 0.6

# ─── Generation determinism ───────────────────────────────────────────
# call_ollama() passes these to the Ollama /api/generate `options` block.
# Before this existed no options were sent at all, so every published run
# used Ollama's default temperature with a random seed and was unseeded.
TEMPERATURE: float = 0.8
SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)

# ─── Benchmark systems ────────────────────────────────────────────────
# Registered retrieval strategies compared in the ablation (src/retrievers.py).
SYSTEMS: tuple[str, ...] = ("A_standalone", "B_gnn", "C_lexical", "D_random", "E_bm25")

# ─── BM25 baseline (System E) ─────────────────────────────────────────
BM25_K1: float = 1.5
BM25_B: float = 0.75
