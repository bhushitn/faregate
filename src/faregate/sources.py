"""Source registry and ingestion pipeline for the knowledge corpus.

Sources are provider documentation pages served as markdown. Adding a
provider means adding rows here; the client enforces robots.txt, rate
limits, and per-domain budgets for every source uniformly.
"""

from __future__ import annotations

from dataclasses import dataclass

from faregate.client import FetchClient
from faregate.corpus import SnapshotRecord, SnapshotStore


@dataclass(frozen=True)
class Source:
    name: str
    provider: str
    url: str


SOURCES: list[Source] = [
    Source("anthropic-pricing", "anthropic", "https://platform.claude.com/docs/en/about-claude/pricing.md"),
    Source("anthropic-models", "anthropic", "https://platform.claude.com/docs/en/about-claude/models/overview.md"),
    Source("anthropic-prompt-caching", "anthropic", "https://platform.claude.com/docs/en/build-with-claude/prompt-caching.md"),
    Source("anthropic-batch", "anthropic", "https://platform.claude.com/docs/en/build-with-claude/batch-processing.md"),
    Source("anthropic-context-windows", "anthropic", "https://platform.claude.com/docs/en/build-with-claude/context-windows.md"),
    # Mistral was the planned second provider, but its markdown doc endpoints
    # were removed in a site restructure (llms.txt still lists them, all 404).
    # xAI serves current markdown with pricing tables and an allow-all robots.
    Source("xai-models", "xai", "https://docs.x.ai/developers/models.md"),
    Source("xai-pricing", "xai", "https://docs.x.ai/developers/pricing.md"),
]


def ingest_all(store: SnapshotStore, client: FetchClient) -> list[SnapshotRecord]:
    """Fetch every registered source and snapshot it. Returns manifest events."""
    records = []
    for src in SOURCES:
        content = client.fetch(src.url)
        rec = store.save(src.url, src.provider, content)
        records.append(rec)
    return records
