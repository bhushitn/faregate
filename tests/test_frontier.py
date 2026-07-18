"""Frontier and recommendation logic against hand-built points."""

import pytest

from faregate.frontier import CandidatePoint, pareto, recommend
from faregate.pricebook import ModelPrice, PriceBook

PB = PriceBook(
    models={m: ModelPrice("p", 1, 5, None, None) for m in ("a", "b", "c", "d")},
    batch_discount=None,
    knowledge_version="testver",
    knowledge_as_of="20260718T000000Z",
)


def _p(model: str, cost: float, q: float, lo: float | None = None) -> CandidatePoint:
    return CandidatePoint(model, cost, q, lo if lo is not None else q - 0.02, q + 0.02)


def test_pareto_removes_dominated() -> None:
    pts = [_p("a", 1.0, 0.80), _p("b", 2.0, 0.75), _p("c", 3.0, 0.90)]
    assert [p.model for p in pareto(pts)] == ["a", "c"]  # b costs more than a, scores less


def test_pareto_keeps_all_when_monotone() -> None:
    pts = [_p("a", 1.0, 0.7), _p("b", 2.0, 0.8), _p("c", 3.0, 0.9)]
    assert len(pareto(pts)) == 3


def test_recommend_cheapest_clearing_bar() -> None:
    pts = [
        _p("cheap-weak", 0.5, 0.70, lo=0.65),
        _p("mid", 1.0, 0.93, lo=0.90),
        _p("incumbent-big", 4.0, 0.95, lo=0.92),
    ]
    rec = recommend(pts, "incumbent-big", PB, "classification", monthly_calls=10_000)
    # bar = 0.95 - 0.02 = 0.93; cheap-weak's ci_low 0.65 fails, mid's 0.90 fails...
    assert rec["recommended"] == "incumbent-big"
    assert rec["action"] == "keep"


def test_recommend_substitutes_when_ci_clears() -> None:
    pts = [
        _p("small", 1.0, 0.94, lo=0.935),
        _p("incumbent-big", 4.0, 0.95, lo=0.92),
    ]
    rec = recommend(pts, "incumbent-big", PB, "classification", monthly_calls=10_000)
    assert rec["recommended"] == "small"
    assert rec["action"] == "substitute"
    # (4.0 - 1.0) per 1k * 10k calls = $30/month
    assert rec["monthly_dollar_delta"] == pytest.approx(30.0)
    assert rec["quality_delta"] == pytest.approx(-0.01)
    assert rec["knowledge_version"] == "testver"


def test_never_recommends_pricier_model() -> None:
    pts = [_p("incumbent-small", 1.0, 0.90, lo=0.88), _p("big", 4.0, 0.99, lo=0.97)]
    rec = recommend(pts, "incumbent-small", PB, "classification", monthly_calls=1000)
    assert rec["action"] == "keep"  # big clears the bar but costs more


def test_unknown_incumbent_raises() -> None:
    with pytest.raises(ValueError, match="not among evaluated"):
        recommend([_p("a", 1, 0.9)], "ghost", PB, "classification", 1000)
