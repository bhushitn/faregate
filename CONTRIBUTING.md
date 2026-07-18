# Contributing

Contributions welcome, especially provider adapters and eval datasets.

## Setup

```
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

## Ground rules

1. No pricing figure anywhere in code. Prices live in the versioned corpus
   and are parsed by `pricebook.py`. A PR that hardcodes a price will be
   asked to route it through the corpus.
2. No recommendation without a measured quality delta, and no code path
   that applies a change without a recorded human approval. Tests enforce
   both; do not weaken them.
3. Every chart on the dashboard must be reproducible from committed code
   (`python -m faregate dashboard`).
4. `ruff check`, `mypy src/faregate`, and `pytest` must pass. The retrieval
   regression (`pytest -m retrieval`) downloads the embedding model once.

## Adding a provider adapter

Add a `Source` row in `sources.py` pointing at a markdown endpoint and, if
the pricing table has a new shape, a parser in `pricebook.py` with a fixture
test. The shared client already handles robots.txt, rate limits, retries,
and per-domain budgets; adapters must not make their own network calls.
JavaScript-rendered pages need a rendered-capture path; open an issue first.
