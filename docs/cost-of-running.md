# What Faregate costs to run

A cost tool that hides its own cost fails its own premise. Every number
below is either measured on this repository or priced from the corpus price
book (knowledge version stamped), the same way Faregate prices everything
else.

## Demo mode (default)

Zero dollars. No API keys, no network. The frozen corpus snapshot, the
committed retrieval index, the deterministic synthetic logs, the analysis,
the frontier, the dashboard, and the deck all run locally. The only compute
cost is a few seconds of CPU.

## Ingestion and freshness (network, no keys)

`python -m faregate ingest` and `freshness` fetch 7 documentation pages,
rate-limited to one request per second per domain with a 25-request budget.
Cost: bandwidth only (about 320 KB per full ingest). The providers' pages
are public documentation; robots.txt is checked before every fetch.

## Embedding (local, one-time)

Index builds run bge-small-en-v1.5 locally: a one-time ~130 MB model
download from Hugging Face, then roughly 20 seconds of CPU for 259 chunks.
Re-embedding costs nothing but compute; there is no per-token embedding fee
anywhere in the pipeline, which was a deliberate tradeoff recorded in
ADR 0001 D4.

## The LLM judge (the only paid path)

`python -m faregate judge` prints this estimate before making any call,
priced from the corpus at knowledge version 728df3d7048e:

| Step | Cost |
|---|---|
| Generate 180 summaries (3 candidate models x 60 docs) | $4.08 |
| Judge 180 summaries (claude-opus-4-8) | $7.92 uncached / $4.76 cached |
| Second-judge agreement pass (25% subset) | $0.79 |
| Total | $12.79 uncached / $9.63 with prompt caching |

Measured actuals will replace this table after the first real run; until
then the dashboard and deck label judge-dependent numbers "protocol
shipped, unmeasured".

## Continuous integration

The unit job is pure CPU. The retrieval-eval job downloads the embedding
model once and caches it; subsequent runs are CPU only. No CI step calls a
paid API.
