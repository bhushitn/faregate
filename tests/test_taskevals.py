"""Eval harness: determinism, scoring bounds, competence ordering."""

from faregate.taskevals import CANDIDATES, eval_classification, eval_extraction, run_all


def test_deterministic_across_runs() -> None:
    a = eval_classification("claude-haiku-4-5")
    b = eval_classification("claude-haiku-4-5")
    assert a == b


def test_scores_bounded_with_cis() -> None:
    for s in run_all("classification", models=CANDIDATES[:2]):
        assert 0.0 <= s.ci_low <= s.quality <= s.ci_high <= 1.0
        assert s.n == 324


def test_extraction_f1_bounded() -> None:
    s = eval_extraction("grok-build-0-1")
    assert 0.0 < s.quality < 1.0
    assert s.n == 120


def test_stronger_demo_model_scores_higher() -> None:
    strong = eval_classification("claude-opus-4-8")
    weak = eval_classification("grok-build-0-1")
    assert strong.quality > weak.quality
