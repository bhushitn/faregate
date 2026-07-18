"""Evaluation math against known ground truth."""

from faregate.evaluation import bootstrap_ci


def test_bootstrap_point_estimate_exact() -> None:
    point, lo, hi = bootstrap_ci([True] * 8 + [False] * 2)
    assert point == 0.8
    assert lo <= point <= hi


def test_bootstrap_degenerate_all_hits() -> None:
    point, lo, hi = bootstrap_ci([True] * 10)
    assert point == lo == hi == 1.0


def test_bootstrap_deterministic_with_seed() -> None:
    a = bootstrap_ci([True, False] * 20)
    b = bootstrap_ci([True, False] * 20)
    assert a == b
