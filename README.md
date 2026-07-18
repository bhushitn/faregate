# Faregate

**Every token pays a fare; know what you are paying for.** Faregate is a
cost intelligence layer for LLM workloads: it keeps a living, versioned
corpus of provider pricing, finds waste in your inference logs, and proposes
cheaper models only when a measured quality bar says the switch is safe,
with a human approving every change.

[![ci](https://github.com/bhushitn/faregate/actions/workflows/ci.yml/badge.svg)](https://github.com/bhushitn/faregate/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![python](https://img.shields.io/badge/python-3.11%2B-blue)

For most of the time I have been a heavy AI user, cost was invisible: daily
automated Claude routines, agent-built repositories, LLM-assisted analytics,
and no idea what any of it cost or which model each task actually needed.
That blindness is the norm at most companies, and it will not survive
contact with scale. Faregate is the tool I wished existed the day the first
real bill arrived.

![Architecture: one-way data flow from corpus and logs through analysis and
frontier to a human approval](docs/architecture.png)

**Live demo:** the dashboard built from the frozen snapshot is hosted at
[bhushitn.github.io/faregate/dashboard](https://bhushitn.github.io/faregate/dashboard/).

## What you can answer with it

| Business question | Where |
|---|---|
| What are we spending, on what, and where is the waste? | Spend overview and ranked findings, each with the calculation shown |
| Which model should each task class use, without losing quality? | Cost-quality frontier with CI-gated recommendations and an approval queue |
| At what volume does self-hosting an open-weight model beat the API? | Inkling arbitrage sensitivity surface, every input a stated assumption |

## Quickstart

Five commands, no API keys; runs entirely against the frozen snapshot:

```
git clone https://github.com/bhushitn/faregate && cd faregate
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python -m faregate generate
.venv/bin/python -m faregate analyze
.venv/bin/python -m faregate dashboard   # then open docs/dashboard/index.html
```

Or skip the build and read the [hosted dashboard](https://bhushitn.github.io/faregate/dashboard/).

`ingest` and `freshness` refresh the corpus from live provider pages
(network, still no keys). `judge` is the only paid path and prints its own
price before calling anything.

## Headline results (demo snapshot, knowledge version 728df3d7048e)

| Result | Value |
|---|---|
| Retrieval eval, precision@5 | 0.84 (95% bootstrap CI 0.73 to 0.93, n=45) |
| Retrieval eval, precision@1 | 0.47 (CI 0.31 to 0.60) |
| Waste identified on the 60-day demo trace | $303 of $1,218 spend, per-finding calculations shown |
| Frontier recommendation (classification) | substitute opus for haiku: quality delta -0.003, $48.71/month |
| Frontier recommendation (extraction) | keep the incumbent: the cheaper candidate fails the quality bar |
| Judge run, self-priced before execution | $12.79 uncached, $9.63 with prompt caching |

Demo quality scores are simulated to exercise the pipeline and labeled as
such everywhere they appear; the judge protocol measures for real when a key
is present. The retrieval eval's lexical weight was tuned on its own 45
pairs, so treat that set as a dev set until a held-out set exists.

## Positioning

This space is not empty. [LiteLLM](https://github.com/BerriAI/litellm)
tracks spend at the gateway. [Langfuse](https://github.com/langfuse/langfuse)
traces it. [RouteLLM](https://github.com/lm-sys/RouteLLM) redirects it, but
has been unmaintained since August 2024. Budget middleware such as
LLM-Cost-Guardian caps it. [FrugalGPT](https://arxiv.org/abs/2305.05176)
(Chen, Zaharia, Zou, 2023) is the academic prior for cost-aware cascades.
Faregate's contribution is the loop none of them close: analysis to a
quality-gated recommendation to a human-approved change, on top of pricing
knowledge that refreshes instead of decaying. The output is a
LiteLLM-compatible config: integration with the ecosystem, not replacement.

## What v1 does not do

No GPU procurement advice, no quantization tuning, no KV-cache or retrieval
memory profiling (all v2 roadmap). No real billing integrations in demo
mode. No summarization quality numbers until the gated judge run executes.
Not affiliated with any provider. There is no cloud deployment in v1; if
you deploy the ingestion job anywhere, give it network egress to the source
domains and read/write on its own snapshot bucket, nothing else.

## Design decisions

Full record with rejected alternatives in
[docs/adr/0001-architecture.md](docs/adr/0001-architecture.md).

1. **No pricing figure exists in code.** Twenty models are parsed from
   versioned documentation snapshots; every dollar output cites the
   knowledge version that priced it, so any recommendation replays exactly.
   Evidence: `pricebook.py` raises on models missing from the corpus rather
   than guessing.
2. **Recommendations are quality-gated, never cheapest.** The engine picks
   the cheapest Pareto candidate whose quality CI lower bound clears the
   incumbent minus an explicit tolerance, and demonstrably refuses a
   downgrade on the extraction task. Evidence: the frontier eval drove
   three retrieval fixes and rejected a fourth change that measured worse.
3. **No auto-apply path exists, by construction.** The LiteLLM exporter
   takes approval records, not proposals, as input; a unit test fails any
   code path that tries to apply an unapproved change. Cost changes are
   finance decisions, and finance decisions get sign-off.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md); provider adapters are the most
useful contribution. Licensed under [Apache 2.0](LICENSE). What it costs to
run this tool, including its own evaluations, is documented in
[docs/cost-of-running.md](docs/cost-of-running.md).

A note on a secondary audience: this repository doubles as a worked case
study for technical interviews. `docs/deck/` holds a 12-minute presentation
built from the same data as the dashboard, and the honest-results framing
throughout is deliberate. If you use it that way too, keep the caveats
attached to the numbers.
