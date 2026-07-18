"""Regression thresholds run in CI against the frozen snapshot.

Two suites: quality-eval regressions (deterministic, no downloads) run with
the unit tests; the retrieval regression (needs the embedding model) is
marked `retrieval` and runs as its own CI job with a cached model.
Thresholds sit below current measurements so real regressions fail while
noise does not: retrieval currently measures p@1 0.47 / p@5 0.84.
"""

from pathlib import Path

import pytest

from faregate.taskevals import eval_classification, eval_extraction

REPO = Path(__file__).parent.parent


def test_quality_eval_regression_classification() -> None:
    """Demo-mode scores are deterministic; a drop means harness breakage."""
    assert eval_classification("claude-haiku-4-5").quality >= 0.97
    assert eval_classification("claude-opus-4-8").quality >= 0.97
    assert eval_classification("grok-build-0-1").quality <= 0.96


def test_quality_eval_regression_extraction() -> None:
    assert eval_extraction("claude-opus-4-8").quality >= 0.94
    assert eval_extraction("grok-build-0-1").quality <= 0.92


@pytest.mark.retrieval
def test_retrieval_regression_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    from faregate.evaluation import evaluate, load_pairs
    from faregate.retrieval import Index

    index = Index(REPO / "data/demo_corpus/index")
    results = evaluate(index, load_pairs(REPO / "eval/retrieval_pairs.jsonl"))
    assert results["precision@1"]["point"] >= 0.40
    assert results["precision@5"]["point"] >= 0.75
