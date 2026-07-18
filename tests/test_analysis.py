"""Analysis engine against hand-computed dollar figures."""

import pandas as pd
import pytest

from faregate.analysis import (
    attach_costs,
    batch_eligible_realtime,
    context_bloat,
    frontier_on_trivial,
    missing_prompt_caching,
    retry_storms,
)
from faregate.pricebook import ModelPrice, PriceBook

PB = PriceBook(
    models={
        "big": ModelPrice("p", input_per_mtok=10.0, output_per_mtok=50.0,
                          cache_read_per_mtok=1.0, cache_write_5m_per_mtok=12.5),
        "small": ModelPrice("p", input_per_mtok=1.0, output_per_mtok=5.0,
                            cache_read_per_mtok=0.1, cache_write_5m_per_mtok=1.25),
    },
    batch_discount=0.5,
    knowledge_version="testver",
    knowledge_as_of="20260718T000000Z",
)


def _df(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "task": "chat", "team": "t", "model": "small", "status": "ok",
        "prompt_tokens": 1000, "completion_tokens": 100, "cached_read_tokens": 0,
        "system_prompt_tokens": 0, "system_prompt_hash": "h", "batchable": False,
        "api_mode": "realtime",
    }
    return attach_costs(pd.DataFrame([defaults | r for r in rows]), PB)


def test_cost_math_exact() -> None:
    df = _df([{"model": "big", "prompt_tokens": 1_000_000, "completion_tokens": 100_000}])
    # 1M input * $10/MTok + 0.1M output * $50/MTok = 10 + 5 = 15
    assert df["cost"].iloc[0] == pytest.approx(15.0)


def test_cached_tokens_priced_at_cache_read() -> None:
    df = _df([{"model": "big", "prompt_tokens": 1_000_000,
               "cached_read_tokens": 500_000, "completion_tokens": 0}])
    # 0.5M fresh * $10 + 0.5M cached * $1 = 5 + 0.5 = 5.5
    assert df["cost"].iloc[0] == pytest.approx(5.5)


def test_frontier_on_trivial_upper_bound() -> None:
    df = _df([{"model": "big", "task": "classification",
               "prompt_tokens": 1_000_000, "completion_tokens": 100_000}])
    f = frontier_on_trivial(df, PB)
    # actual 15.0; at "small": 1M*$1 + 0.1M*$5 = 1.5; delta 13.5
    assert f.dollars == pytest.approx(13.5)
    assert "UPPER BOUND" in f.calc


def test_missing_caching_math() -> None:
    rows = [{"model": "big", "system_prompt_tokens": 2000, "system_prompt_hash": "sys"}
            for _ in range(11)]
    f = missing_prompt_caching(_df(rows), PB)
    # save: 10 repeats * 2000 tok * (10-1)/MTok = 0.18; premium: 2000*(12.5-10)/1e6 = 0.005
    assert f.dollars == pytest.approx(0.18 - 0.005, abs=0.005)


def test_batch_eligible_is_half_of_spend() -> None:
    df = _df([{"model": "big", "batchable": True,
               "prompt_tokens": 1_000_000, "completion_tokens": 100_000}])
    assert batch_eligible_realtime(df, PB).dollars == pytest.approx(7.5)


def test_retry_storm_counts_failed_cost() -> None:
    df = _df([
        {"model": "big", "status": "error", "prompt_tokens": 1_000_000, "completion_tokens": 0},
        {"model": "big", "status": "ok", "prompt_tokens": 1_000_000, "completion_tokens": 0},
    ])
    assert retry_storms(df).dollars == pytest.approx(10.0)


def test_context_bloat_excess_only() -> None:
    df = _df([{"model": "big", "task": "chat", "prompt_tokens": 20_000, "completion_tokens": 0}])
    # excess over 12k cap: 8000 tokens * $10/MTok = 0.08
    assert context_bloat(df).dollars == pytest.approx(0.08)


def test_unknown_model_raises() -> None:
    with pytest.raises(ValueError, match="absent from price book"):
        _df([{"model": "ghost"}])
