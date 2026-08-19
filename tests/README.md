# `tests/`

```bash
pytest tests/ -v
```

35 tests over a five-node synthetic graph — no real corpus, no LLM, runs in
about 3 seconds.

| Area | What is covered |
|---|---|
| Feature hashing | determinism, normalisation, empty input |
| Graph loading | node/edge counts, bidirectional adjacency, `one_hop` |
| Tensor construction | label grouping, reverse-relation synthesis |
| Negative sampling | true positives excluded, empty input handled |
| Encoder / decoder | output dimensions, per-edge scoring, embedding normalisation |
| Cache persistence | JSON and JSONL round-trips, display-name preservation |
| Retriever | context shape, lexical surfacing, stopwords, URL-derived names |
| Validator | C0 binding forms, C5 compile-scope, `re.compile` discrimination |

The validator tests are regression tests for defects fixed on this branch: C0
rejected `for xb, yb in loader:`, `except ... as e`, lambda parameters,
comprehension variables and tuple unpacking; C5 rejected any file containing
`print(` regardless of whether it sat inside a compiled region. The cache test
covers a `.jsonl` path that used to receive JSON and fail to reload.
