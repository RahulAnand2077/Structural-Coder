# `src/integration_pipeline/` — loading, validation and repair

Loads the CSV graph, provides the keyword-only retrieval baseline, and validates
generated code.

| File | Role |
|---|---|
| `graph_loader.py` | `CsvGraph`, `Node`, `Edge`; adjacency and reverse adjacency; `one_hop` / `multi_hop` / `highest_degree` |
| `retriever.py` | `GraphRetriever` — the lexical baseline used for ablation |
| `validator.py` | `ActiveValidator` — the C0–C5 checks and targeted repairs |
| `pipeline.py` | `CombinedPipeline` — retrieval plus the self-healing loop |

## Validation checks

There are **five** checks. The numbering is historical and skips C4.

| Check | What it verifies |
|---|---|
| **C0** | The code parses; every `import` resolves via `importlib.util.find_spec`; every loaded name is imported, defined, or a builtin |
| **C1** | If the code touches CUDA, it is guarded by `torch.cuda.is_available()` |
| **C2** | When `target_hardware` implies a GPU, the code actually moves work to the device |
| **C3** | `torch` is importable in the current runtime |
| **C5** | Compile probe. An explicit `torch._dynamo.graph_break()` fails outright; `.item()` and `print()` fail only inside a compiled region. The snippet then runs in a subprocess with `torch.compile` forced to the eager backend under `TORCH_LOGS=graph_breaks`, failing on a logged graph break, a runtime exception, or a non-zero exit |

There is **no** `getattr`-based API-existence check and **no** dtype or
mixed-precision check. Earlier revisions of this file described both; they were
never implemented.

Each check returns `pass`, `skipped` or `fail`. `ValidationReport.passed_strict`
requires every check to pass; `passed_with_skips` tolerates skips. Scoring credits
a skip as 0.5.

On macOS without a working C++ toolchain, C5 environment failures are downgraded
to `skipped` rather than `fail` (`c5_mode="auto"`). Pass `c5_mode="strict"` to
disable that.

## Self-healing

`CombinedPipeline.run(..., enable_self_heal=True)` re-validates after each
targeted repair, up to `max_repair_iterations` (default 3): insert `import
torch` (C0), add a device guard and rewrite `.cuda()` → `.to(device)` (C1),
promote a GPU path (C2), strip graph-break patterns (C5). The benchmark scripts
do not invoke this loop; they score raw first-pass output.

## Lexical retriever modes

- `microscope` — 1-hop neighbourhood of the seed
- `detective` (default) — 2-hop, up to 600 nodes
- `telescope` — the 30 highest-degree nodes, ignoring the query
