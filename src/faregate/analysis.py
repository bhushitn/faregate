"""Usage analysis engine: spend attribution and waste detection.

All operations are vectorized pandas over the log DataFrame; prices come
exclusively from the corpus-derived PriceBook. Every finding carries the
dollar figure, the calculation that produced it, and the knowledge version
it was priced against.

Findings that suggest a cheaper model are UPPER BOUNDS pending the Tier 3
quality gate; nothing here is a recommendation by itself (ADR 0001 D5).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from faregate.pricebook import PriceBook

FRONTIER_INPUT_THRESHOLD = 5.0   # $/MTok at or above which a model is "frontier"
TRIVIAL_TASKS = ("classification", "extraction")
CACHE_MIN_PREFIX_TOKENS = 1024   # below provider minimum cacheable prefix
CACHE_MIN_REPEATS = 10
CONTEXT_CAP_TOKENS = 12_000      # assumed compaction target for chat history


@dataclass(frozen=True)
class Finding:
    name: str
    dollars: float
    calc: str
    details: dict[str, Any] = field(default_factory=dict)


def load_logs(path: Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    df["ts"] = pd.to_datetime(df["ts"], unit="s")
    return df


def attach_costs(df: pd.DataFrame, pb: PriceBook) -> pd.DataFrame:
    """Add per-call cost columns. Failed attempts are billed like any call."""
    prices = pd.DataFrame(
        {
            "model": list(pb.models),
            "in_price": [m.input_per_mtok for m in pb.models.values()],
            "out_price": [m.output_per_mtok for m in pb.models.values()],
            "cache_read_price": [m.cache_read_per_mtok or 0.0 for m in pb.models.values()],
        }
    )
    missing = set(df["model"]) - set(prices["model"])
    if missing:
        raise ValueError(f"models absent from price book (corpus stale?): {sorted(missing)}")
    out = df.merge(prices, on="model", how="left")
    fresh = out["prompt_tokens"] - out["cached_read_tokens"]
    out["cost"] = (
        fresh * out["in_price"]
        + out["cached_read_tokens"] * out["cache_read_price"]
        + out["completion_tokens"] * out["out_price"]
    ) / 1e6
    return out


def spend_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "total": round(float(df["cost"].sum()), 2),
        "by_team": df.groupby("team")["cost"].sum().round(2).to_dict(),
        "by_task": df.groupby("task")["cost"].sum().round(2).to_dict(),
        "by_model": df.groupby("model")["cost"].sum().round(2).to_dict(),
    }


def frontier_on_trivial(df: pd.DataFrame, pb: PriceBook) -> Finding:
    cheap_name, cheap = pb.cheapest()
    mask = df["task"].isin(TRIVIAL_TASKS) & (df["in_price"] >= FRONTIER_INPUT_THRESHOLD)
    sub = df[mask]
    counterfactual = (
        sub["prompt_tokens"] * cheap.input_per_mtok
        + sub["completion_tokens"] * cheap.output_per_mtok
    ).sum() / 1e6
    actual = float(sub["cost"].sum())
    return Finding(
        name="frontier_model_on_trivial_task",
        dollars=round(actual - float(counterfactual), 2),
        calc=(
            f"sum(cost) of {len(sub)} classification/extraction calls on models with input "
            f">= ${FRONTIER_INPUT_THRESHOLD}/MTok (${actual:,.2f}) minus the same tokens priced "
            f"at the corpus-cheapest model {cheap_name} (${counterfactual:,.2f}). UPPER BOUND "
            f"pending Tier 3 quality gate."
        ),
        details={"calls": int(len(sub)), "teams": sorted(sub["team"].unique().tolist())},
    )


def missing_prompt_caching(df: pd.DataFrame, pb: PriceBook) -> Finding:
    """Repeated large system prefixes sent uncached.

    Assumes repeats land within the 5-minute cache TTL (agent loops and
    bursty traffic; optimistic for sparse traffic and stated as such).
    Savings per group: (n-1) reads at cache-read price replace full input
    price; one write premium is paid on the first call.
    """
    cacheable = df[
        (df["system_prompt_tokens"] >= CACHE_MIN_PREFIX_TOKENS)
        & (df["cached_read_tokens"] == 0)
        & (df["status"] == "ok")
    ]
    total = 0.0
    groups = 0
    for (model, _h), grp in cacheable.groupby(["model", "system_prompt_hash"]):
        if len(grp) < CACHE_MIN_REPEATS:
            continue
        mp = pb.models[model]
        if mp.cache_read_per_mtok is None or mp.cache_write_5m_per_mtok is None:
            continue  # provider does not publish cache-write pricing
        sys_tok = float(grp["system_prompt_tokens"].iloc[0])
        n = len(grp)
        save = (n - 1) * sys_tok * (mp.input_per_mtok - mp.cache_read_per_mtok) / 1e6
        premium = sys_tok * (mp.cache_write_5m_per_mtok - mp.input_per_mtok) / 1e6
        total += save - premium
        groups += 1
    return Finding(
        name="missing_prompt_caching",
        dollars=round(total, 2),
        calc=(
            f"for each of {groups} (model, system prompt) groups with >= {CACHE_MIN_REPEATS} "
            f"uncached repeats of a prefix >= {CACHE_MIN_PREFIX_TOKENS} tokens: "
            "(n-1) * prefix_tokens * (input_price - cache_read_price) minus one 5m write "
            "premium. Assumes repeats fall within the cache TTL."
        ),
        details={"groups": groups},
    )


def batch_eligible_realtime(df: pd.DataFrame, pb: PriceBook) -> Finding:
    if pb.batch_discount is None:
        return Finding("batch_eligible_realtime", 0.0, "no batch discount found in corpus")
    sub = df[df["batchable"] & (df["api_mode"] == "realtime") & (df["status"] == "ok")]
    dollars = float(sub["cost"].sum()) * pb.batch_discount
    return Finding(
        name="batch_eligible_realtime",
        dollars=round(dollars, 2),
        calc=(
            f"{len(sub)} batch-tolerant calls submitted realtime, spend ${sub['cost'].sum():,.2f} "
            f"* corpus batch discount {pb.batch_discount:.0%}."
        ),
        details={"calls": int(len(sub))},
    )


def retry_storms(df: pd.DataFrame) -> Finding:
    failed = df[df["status"] == "error"]
    return Finding(
        name="retry_storms",
        dollars=round(float(failed["cost"].sum()), 2),
        calc=f"sum(cost) of {len(failed)} failed attempts that were billed before a retry succeeded.",
        details={"failed_calls": int(len(failed))},
    )


def context_bloat(df: pd.DataFrame) -> Finding:
    """Chat prompts beyond an assumed compaction cap.

    Assumes history above CONTEXT_CAP_TOKENS could be compacted away without
    quality loss; the cap is a parameter, not a measurement.
    """
    chat = df[(df["task"] == "chat") & (df["status"] == "ok")]
    excess = (chat["prompt_tokens"] - CONTEXT_CAP_TOKENS).clip(lower=0)
    dollars = float((excess * chat["in_price"]).sum()) / 1e6
    return Finding(
        name="context_bloat",
        dollars=round(dollars, 2),
        calc=(
            f"sum over chat calls of max(0, prompt_tokens - {CONTEXT_CAP_TOKENS}) * input_price: "
            f"history that an assumed compaction cap of {CONTEXT_CAP_TOKENS} tokens would remove."
        ),
        details={"calls_over_cap": int((excess > 0).sum())},
    )


def analyze(log_path: Path, pb: PriceBook) -> dict[str, Any]:
    df = attach_costs(load_logs(log_path), pb)
    findings = [
        frontier_on_trivial(df, pb),
        missing_prompt_caching(df, pb),
        batch_eligible_realtime(df, pb),
        retry_storms(df),
        context_bloat(df),
    ]
    findings.sort(key=lambda f: -f.dollars)
    return {
        "knowledge_version": pb.knowledge_version,
        "knowledge_as_of": pb.knowledge_as_of,
        "spend": spend_summary(df),
        "findings": [f.__dict__ for f in findings],
    }


def report_json(log_path: Path, pb: PriceBook) -> str:
    return json.dumps(analyze(log_path, pb), indent=2, default=str)
