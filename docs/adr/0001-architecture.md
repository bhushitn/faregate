# ADR 0001: Faregate architecture

Status: accepted at checkpoint 1, 2026-07-18.
Scope: name, tier boundaries, corpus versioning, embedding and retrieval,
frontier methodology, approval workflow. Each decision records one rejected
alternative and the reason it lost.

## D1. Name: Faregate

**Decision.** The product is Faregate. Repo slug `faregate`, package name
`faregate`. Narrative title for deck and dashboard landing stays
"The Price of Thought". Tagline: "every token pays a fare; know what you are
paying for."

**Evidence.** Checked 2026-07-18. The working name Tollgate failed three of
its own criteria: the PyPI and npm package names are both registered, and the
GitHub namespace is occupied by OpenTollGate, an active Bitcoin/Lightning
payment protocol (58 stars, plus tollgate-os and an Aragon crypto DAO tool
named tollgate). A hiring panel that searches the name lands on a crypto
project, which the brief explicitly forbids. Faregate is free on PyPI and npm;
the top GitHub collision has 3 stars and is unrelated.

**Rejected alternative.** Keeping Tollgate with a suffixed package name
(`tollgate-ai`). Rejected because the search collision with a live crypto
protocol is permanent and outside our control, and a suffixed package name
concedes the brand anyway.

## D2. Tier boundaries: one-way data flow, no proxy

**Decision.** Four components with strictly one-way data flow:

1. **Knowledge corpus (Tier 1).** Ingests provider pricing and model metadata.
   Knows nothing about user workloads. Append-only, versioned.
2. **Usage analysis (Tier 2).** Pure functions over inference logs plus
   read-only corpus lookups. Produces quantified waste findings. Writes
   nothing back to either input.
3. **Recommendation engine (Tier 3).** Reads findings and corpus, runs
   evaluations, emits draft proposals. Never mutates configuration.
4. **Decision surface.** The only component that changes state, and only on
   recorded human approval. Exports LiteLLM-compatible config as a
   human-triggered action.

The boundary rule an engineer can check in review: Tier N code imports from
Tier N-1 interfaces only, and the sole write path to routing configuration
passes through an approval record.

**Rejected alternative.** Gateway architecture: sit in the request path as a
proxy or LiteLLM middleware and observe spend live. Rejected because it
couples the product to production traffic (adoption requires a routing
change before delivering any value), makes an offline zero-key demo
impossible, and duplicates what LiteLLM and Langfuse already do well.
Faregate analyzes logs those tools emit; it does not replace them.

## D3. Corpus versioning: append-only content-addressed snapshots

**Decision.** Every ingested document is stored as a raw snapshot at
`corpus/raw/<domain>/<UTC-timestamp>_<sha256-prefix>.<ext>` with a parsed
normalized record pointing back to its snapshot. An append-only
`manifest.jsonl` records every ingest event. A **knowledge version** is the
hash of the manifest prefix at a point in time; every recommendation stores
the knowledge version it was generated against, so any past recommendation
replays exactly. The freshness monitor compares live page hashes against the
latest snapshot and flags staleness; every downstream surface displays
"generated against knowledge as of DATE". Demo mode ships a frozen snapshot
directory, so the repo runs with no network and no keys.

**Rejected alternative.** Git as the corpus store (commit each scrape,
resolve versions via commit history). Rejected because replay would require
checkout gymnastics inside a running app, raw HTML snapshots bloat the
repository clone for every user, and a manifest hash is a simpler primitive
to cite inside a recommendation record than a git ref.

## D4. Embedding and retrieval: small local model, exact search

**Decision.** Embeddings from a small open sentence-embedding model in the
bge-small / gte-small class, run locally via sentence-transformers, final
model pinned at Tier 1 build time after verifying current MTEB retrieval
standings (per the anti-goal, no benchmark claim asserted from memory).
Local is non-negotiable: the demo must embed and retrieve offline with zero
API keys. Chunking is structure-aware: split on document sections, keep
pricing tables intact as single chunks, target roughly 400 tokens with
modest overlap; pricing facts live in tables and a table split mid-row is
unanswerable. Retrieval is exact cosine search over normalized vectors in
numpy. Evaluation: a labeled set of at least 40 question-to-passage pairs,
precision@k with bootstrap confidence intervals, run in CI against the
frozen snapshot with a regression threshold.

**Rejected alternative.** Hosted embedding API (better quality per MTEB)
plus a vector database. Rejected on both halves: an API key breaks the
offline demo and adds a per-ingest cost the tool would have to bill itself
for, and at corpus scale (thousands of chunks, not millions) exact search
answers in milliseconds, so an approximate-nearest-neighbor dependency adds
operational surface with no measurable benefit. Revisit only if the corpus
exceeds roughly 100k chunks.

**Build-time amendments (2026-07-18, checkpoint 2).** Embedding model pinned
to BAAI/bge-small-en-v1.5 after checking current small-model retrieval
roundups (bge-small remains the standard CPU-tiny retrieval pick; larger
local models like nomic-embed or qwen3-embedding retrieve better but exceed
the CPU-tiny budget; sources in the checkpoint log). The retrieval eval then
drove two changes: (1) a lexical re-rank over the dense top-50 (query-term
overlap, digit-bearing terms weighted double as an IDF proxy), because pure
dense retrieval confused providers (grok context-window queries retrieved
Anthropic's context-window doc) and drowned exact model IDs; (2) MDX tag and
non-breaking-space normalization at chunk time. Splitting large tables into
header-plus-row-group chunks was tried and measurably hurt, so tables stay
atomic. The lexical weight (0.5) was chosen on the 45-pair labeled set,
which therefore functions as a dev set; results are reported against it with
that caveat until a held-out set exists.

**Deferred, not dead.** The embedding step is a single function boundary
(texts in, vectors out), so a hosted-embedding adapter and an ANN index are
v2 drop-ins, not rewrites. Planned as follow-up work now that the local
reference implementation and the retrieval eval exist: the eval is the
acceptance test, and a hosted backend ships only if it beats the local
model's precision@k by more than the confidence interval, with its per-ingest
cost added to docs/cost-of-running.md. A cross-encoder reranker sits in the
same bucket: measurable quality lever, only after the eval proves the need.

## D5. Frontier methodology: Pareto set with quality bars, never cheapest

**Decision.** Per task class (classification, extraction, summarization,
chat, agent loops):

1. Build a small eval suite (accuracy, F1, or LLM-judge rubric with judge
   agreement against human-style labels reported).
2. Run every candidate model; quality score carries a bootstrap confidence
   interval.
3. Cost per candidate is dollars per 1,000 task calls, computed from measured
   token usage priced against the corpus at the current knowledge version.
4. The frontier is the Pareto set in (cost, quality): a candidate survives if
   no other candidate is both cheaper and better.
5. Recommendation rule: cheapest frontier candidate whose quality confidence
   interval **lower bound** clears the task-class quality bar. The bar
   defaults to the incumbent model's point score minus an explicit,
   configurable tolerance, so every recommendation states the measured
   quality delta next to the dollar delta.

FrugalGPT (Chen, Zaharia, Zou, 2023) is the academic prior for cost-aware
model selection; verify the citation at Tier 3 build time and position
honestly: Faregate contributes a productionized decision layer with living
knowledge and human approval, not a new cascade algorithm.

**Rejected alternative.** Scalarized objective (maximize quality minus
lambda times cost). Rejected because the weight is arbitrary, it buries the
tradeoff a human approver needs to see, and it can recommend a quality drop
no one agreed to. The Pareto set plus an explicit bar keeps the quality
concession visible and bounded.

## D6. Approval workflow: proposals as diffs, append-only audit log

**Decision.** Every recommendation becomes a draft change proposal: a
structured record (proposal id, task class, current model, proposed model,
measured quality delta with CI, dollar delta, knowledge version) rendered as
a reviewable config diff. States: draft, approved, edited, rejected. Every
transition appends to an audit log (JSONL) recording actor, action,
timestamp, and knowledge version. Applying an approved proposal is a
separate human-triggered export to a LiteLLM-compatible config file. No code
path applies a change without a recorded approval; a unit test enforces
this by construction (the exporter takes an approval record, not a
proposal, as input).

**Rejected alternative.** Auto-apply with canary and rollback. Operationally
fashionable, wrong product: a cost-driven model substitution silently
changes output quality, the blast radius is every downstream consumer, and
rollback cannot un-send bad responses. Cost changes are finance decisions
and finance decisions get sign-off. This stance is a feature the deck argues
for, not a limitation.

## D7. Deployment posture: local-first, interface-gated backends

**Decision.** The demo runs on the local filesystem, but the two stateful
boundaries are defined as narrow interfaces so enterprise backends are
adapters, not rewrites:

1. **Snapshot store** (put/get/list plus append-only manifest). The
   content-addressed layout maps one-to-one onto any object store: S3 or
   GCS or Azure Blob for cloud customers, MinIO or any S3-compatible store
   for on-prem and neocloud. Filesystem is simply the first backend.
2. **Log source** (iterate normalized inference records). The demo reads
   generated JSONL files; the same interface fronts S3 exports, CloudWatch,
   Splunk, or a LiteLLM/Langfuse export job. Faregate consumes logs wherever
   they land, which is exactly what makes it deployable across multi-cloud,
   single cloud, and on-prem estates without sitting in any serving path.

The analysis and recommendation tiers are stateless functions over those two
interfaces, so horizontal scale is trivial and the corpus is shared
read-only. This is why the D2 gateway rejection strengthens rather than
weakens the scale story: a proxy must be deployed inside every serving
environment a customer runs, while a log analyzer deploys once next to
wherever logs aggregate.

**Rejected alternative.** Building the S3/Blob/on-prem adapters in v1.
Rejected as speculative: the interfaces cost nothing to define, the adapters
cost real build budget and cannot be demoed offline. They become worthwhile
once a first enterprise target is chosen.
