"""Price book parser against fixture excerpts of the real snapshots."""

from pathlib import Path

from faregate.corpus import SnapshotStore
from faregate.pricebook import build_pricebook

ANTHROPIC_FIXTURE = """# Pricing

| Model | Base Input Tokens | 5m Cache Writes | 1h Cache Writes | Cache Hits & Refreshes | Output Tokens |
| ----- | ----------------- | --------------- | --------------- | ---------------------- | ------------- |
| Claude Opus 4.8 | $5 / MTok | $6.25 / MTok | $10 / MTok | $0.50 / MTok | $25 / MTok |
| Claude Sonnet 5 [through August 31, 2026](/x) | $2 / MTok | $2.50 / MTok | $4 / MTok | $0.20 / MTok | $10 / MTok |
| Claude Sonnet 5 starting September 1, 2026 | $3 / MTok | $3.75 / MTok | $6 / MTok | $0.30 / MTok | $15 / MTok |

The Batch API allows asynchronous processing of large volumes of requests
with a 50% discount on both input and output tokens.
"""

XAI_FIXTURE = """# Models

| Model | Context | Input / 1M tokens | Cached input / 1M tokens | Output / 1M tokens |
| --- | --- | --- | --- | --- |
| grok-4.5 (< 200k prompt tokens) | 500k | $2.00 | $0.50 | $6.00 |
| grok-4.5 (≥ 200k prompt tokens) | 500k | $4.00 | $1.00 | $12.00 |
"""


def _store(tmp_path: Path) -> SnapshotStore:
    store = SnapshotStore(tmp_path)
    store.save("https://a.test/pricing.md", "anthropic", ANTHROPIC_FIXTURE.encode())
    store.save("https://x.test/models.md", "xai", XAI_FIXTURE.encode())
    return store


def test_parses_both_providers(tmp_path: Path) -> None:
    pb = build_pricebook(_store(tmp_path))
    assert pb.models["claude-opus-4-8"].input_per_mtok == 5.0
    assert pb.models["claude-opus-4-8"].output_per_mtok == 25.0
    assert pb.models["claude-opus-4-8"].cache_read_per_mtok == 0.50
    assert pb.models["grok-4-5"].input_per_mtok == 2.0
    assert pb.models["grok-4-5"].output_per_mtok == 6.0


def test_first_dated_row_wins(tmp_path: Path) -> None:
    pb = build_pricebook(_store(tmp_path))
    assert pb.models["claude-sonnet-5"].input_per_mtok == 2.0  # introductory row


def test_long_context_rows_skipped(tmp_path: Path) -> None:
    pb = build_pricebook(_store(tmp_path))
    assert pb.models["grok-4-5"].input_per_mtok == 2.0  # not the >=200k rate


def test_batch_discount_found(tmp_path: Path) -> None:
    assert build_pricebook(_store(tmp_path)).batch_discount == 0.5
