"""Price book derived from the versioned knowledge corpus.

No pricing figure in Faregate lives anywhere except the corpus (ADR 0001,
anti-goals). This module parses the latest provider pricing snapshots into a
normalized price book stamped with the knowledge version that produced it,
so every downstream dollar figure is replayable.

Prices are USD per million tokens (MTok).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from faregate.corpus import SnapshotStore

_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_PRICE_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class ModelPrice:
    provider: str
    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None
    cache_write_5m_per_mtok: float | None


@dataclass(frozen=True)
class PriceBook:
    models: dict[str, ModelPrice]
    batch_discount: float | None
    knowledge_version: str
    knowledge_as_of: str

    def cheapest(self) -> tuple[str, ModelPrice]:
        """Cheapest model by input+output price. Cost floor for upper-bound
        savings estimates; never a recommendation by itself (Tier 3 gates on
        quality)."""
        return min(
            self.models.items(), key=lambda kv: kv[1].input_per_mtok + kv[1].output_per_mtok
        )


def _slug(name: str) -> str:
    name = _LINK_RE.sub(r"\1", name)
    name = re.sub(r"\((?:[^)]*)\)", "", name)
    # Drop date-qualified tails like "through August 31, 2026".
    name = re.sub(r"\b(through|starting)\b.*$", "", name, flags=re.IGNORECASE)
    name = name.strip().lower().replace(".", "-")
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _price(cell: str) -> float | None:
    m = _PRICE_RE.search(cell)
    return float(m.group(1)) if m else None


def _parse_anthropic(text: str) -> dict[str, ModelPrice]:
    """Parse the model pricing table (header contains 'Base Input Tokens').

    Where a model appears twice with date qualifiers (introductory pricing),
    the first row wins: the corpus snapshot's currently-effective rate.
    """
    models: dict[str, ModelPrice] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "Base Input Tokens" not in line or not line.lstrip().startswith("|"):
            continue
        for row in lines[i + 2 :]:
            if not row.lstrip().startswith("|"):
                break
            cells = _cells(row)
            if len(cells) < 6:
                continue
            slug = _slug(cells[0])
            prices = [_price(c) for c in cells[1:6]]
            if not slug or prices[0] is None or prices[4] is None or slug in models:
                continue
            models[slug] = ModelPrice(
                provider="anthropic",
                input_per_mtok=prices[0],
                cache_write_5m_per_mtok=prices[1],
                cache_read_per_mtok=prices[3],
                output_per_mtok=prices[4],
            )
        break
    return models


def _parse_xai(text: str) -> dict[str, ModelPrice]:
    """Parse the xAI text pricing table; base rates only (< 200k rows)."""
    models: dict[str, ModelPrice] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "Input / 1M tokens" not in line or not line.lstrip().startswith("|"):
            continue
        for row in lines[i + 2 :]:
            if not row.lstrip().startswith("|"):
                break
            cells = _cells(row)
            if len(cells) < 5 or "≥" in cells[0]:  # skip long-context (>=) rows
                continue
            name = cells[0].split("(")[0].strip()
            slug = _slug(name)
            inp, cached, out = _price(cells[2]), _price(cells[3]), _price(cells[4])
            if not slug or inp is None or out is None or slug in models:
                continue
            models[slug] = ModelPrice(
                provider="xai",
                input_per_mtok=inp,
                cache_read_per_mtok=cached,
                cache_write_5m_per_mtok=None,
                output_per_mtok=out,
            )
        break
    return models


def build_pricebook(store: SnapshotStore) -> PriceBook:
    """Build the price book from the latest corpus snapshots."""
    models: dict[str, ModelPrice] = {}
    batch_discount: float | None = None
    for rec in store.latest_records():
        text = store.read(rec).decode("utf-8", errors="replace")
        if rec.provider == "anthropic" and "Base Input Tokens" in text:
            models.update(_parse_anthropic(text))
            if "50% discount on both input and output" in text:
                batch_discount = 0.5
        elif rec.provider == "xai" and "Input / 1M tokens" in text:
            for slug, mp in _parse_xai(text).items():
                models.setdefault(slug, mp)
    if not models:
        raise ValueError("no pricing tables found in corpus; run ingest first")
    as_of = store.knowledge_as_of()
    assert as_of is not None
    return PriceBook(
        models=models,
        batch_discount=batch_discount,
        knowledge_version=store.knowledge_version(),
        knowledge_as_of=as_of,
    )
