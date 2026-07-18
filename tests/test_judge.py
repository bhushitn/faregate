"""Judge protocol: gate behavior, cost estimate math, runner with fake client."""

import json
from pathlib import Path

import pytest

from faregate.judge import (
    GEN_CANDIDATES,
    JudgeUnavailableError,
    estimate_cost,
    run,
)
from faregate.pricebook import ModelPrice, PriceBook

PB = PriceBook(
    models={
        "claude-opus-4-8": ModelPrice("anthropic", 5.0, 25.0, 0.5, 6.25),
        "claude-sonnet-5": ModelPrice("anthropic", 2.0, 10.0, 0.2, 2.5),
        "claude-haiku-4-5": ModelPrice("anthropic", 1.0, 5.0, 0.1, 1.25),
    },
    batch_discount=0.5,
    knowledge_version="testver",
    knowledge_as_of="20260718T000000Z",
)


def test_gate_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(JudgeUnavailableError, match="ANTHROPIC_API_KEY"):
        run()


def test_estimate_generation_hand_computed() -> None:
    est = estimate_cost(PB, n_docs=60)
    # opus: 60*(6000*5 + 500*25)/1e6 = 2.55 ; sonnet 1.02 ; haiku 0.51
    assert est.generation_usd == pytest.approx(2.55 + 1.02 + 0.51, abs=0.01)
    assert est.total_usd == pytest.approx(
        est.generation_usd + est.judging_usd + est.agreement_usd, abs=0.01
    )
    assert est.total_cached_usd < est.total_usd
    assert est.knowledge_version == "testver"


class FakeBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class FakeClient:
    """Returns a summary for generation calls, JSON scores for judge calls."""

    class messages:  # noqa: N801 - mimics SDK surface
        @staticmethod
        def create(**kwargs):  # type: ignore[no-untyped-def]
            if "output_config" in kwargs:
                return type("R", (), {"content": [FakeBlock(json.dumps({
                    "coverage": 5, "faithfulness": 4, "concision": 4,
                    "actionability": 5, "rationale": "solid"}))]})
            return type("R", (), {"content": [FakeBlock("A fine summary.")]})


def test_run_with_fake_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(Path(__file__).parent.parent)  # repo root for data paths
    import faregate.judge as judge_mod

    monkeypatch.setattr(judge_mod, "RESULTS_DIR", tmp_path)
    stats = run(client=FakeClient(), n_docs=2)
    assert set(stats) == set(GEN_CANDIDATES)
    for s in stats.values():
        assert s["quality"] == pytest.approx(18 / 20)
    lines = (tmp_path / "summarization_judgments.jsonl").read_text().splitlines()
    assert len(lines) == 2 * len(GEN_CANDIDATES)
