# `scripts/`

No runner scripts are committed. Earlier revisions of this file documented a
`run_research_pipeline.py` that does not exist.

Use the benchmark entry points instead:

```bash
python benchmark/evaluate.py --no-llm            # retrieval metrics, no Ollama
python benchmark/evaluate.py --samples 3 --allow-exec
python benchmark/interactive_comparison.py --model llama3.1:8b
```

Or drive the pipeline directly — see the library example in the root README.
