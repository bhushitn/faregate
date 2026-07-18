"""LLM-judge summarization evaluation: real protocol behind an API-key gate.

Design decision (checkpoint 4, option b): no simulated judge. Demo mode
ships the rubric, the protocol, and a cost estimate priced from the corpus
price book; the eval runs for real when a key is present. Until then the
honest slide reports "protocol shipped, unmeasured".

The runner uses the Anthropic SDK with adaptive thinking off the table for
short scoring calls, structured JSON output, and prompt caching on the
rubric + document prefix (each document is judged once per candidate).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from faregate.pricebook import PriceBook

RUBRIC_PATH = Path("docs/rubrics/summarization.md")
DATASET_PATH = Path("data/evals/summarization.jsonl")
RESULTS_DIR = Path("data/judge_results")

JUDGE_MODEL = "claude-opus-4-8"
SECOND_JUDGE_MODEL = "claude-sonnet-5"
# Candidates limited to Anthropic models until an xAI client lands; the
# frontier for summarization is computed over whichever candidates have
# judge scores.
GEN_CANDIDATES = ("claude-opus-4-8", "claude-sonnet-5", "claude-haiku-4-5")

# Token-shape assumptions for the estimate, stated not measured:
DOC_TOKENS = 6000
SUMMARY_OUT_TOKENS = 500
RUBRIC_TOKENS = 800
JUDGE_OUT_TOKENS = 300
AGREEMENT_SUBSET = 0.25

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "coverage": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "faithfulness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "concision": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "actionability": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "rationale": {"type": "string"},
    },
    "required": ["coverage", "faithfulness", "concision", "actionability", "rationale"],
    "additionalProperties": False,
}


class JudgeUnavailableError(RuntimeError):
    """Raised in demo mode: the judge needs a real API credential."""


@dataclass(frozen=True)
class JudgeCostEstimate:
    generation_usd: float
    judging_usd: float
    judging_cached_usd: float
    agreement_usd: float
    total_usd: float
    total_cached_usd: float
    knowledge_version: str


def estimate_cost(pb: PriceBook, n_docs: int = 60) -> JudgeCostEstimate:
    """Price the full judge run from the corpus price book.

    Cached variant assumes the rubric+document prefix is written once per
    document and read for the remaining candidates at the cache-read rate.
    """
    gen = 0.0
    for m in GEN_CANDIDATES:
        mp = pb.models[m]
        gen += (n_docs * DOC_TOKENS * mp.input_per_mtok
                + n_docs * SUMMARY_OUT_TOKENS * mp.output_per_mtok) / 1e6

    judge = pb.models[JUDGE_MODEL]
    n_judgments = n_docs * len(GEN_CANDIDATES)
    in_tok = DOC_TOKENS + RUBRIC_TOKENS + SUMMARY_OUT_TOKENS
    judging = (n_judgments * in_tok * judge.input_per_mtok
               + n_judgments * JUDGE_OUT_TOKENS * judge.output_per_mtok) / 1e6

    # Cached: per doc, one full-price write of (rubric+doc), then reads.
    assert judge.cache_read_per_mtok is not None and judge.cache_write_5m_per_mtok is not None
    prefix = DOC_TOKENS + RUBRIC_TOKENS
    per_doc_in = (prefix * judge.cache_write_5m_per_mtok
                  + (len(GEN_CANDIDATES) - 1) * prefix * judge.cache_read_per_mtok
                  + len(GEN_CANDIDATES) * SUMMARY_OUT_TOKENS * judge.input_per_mtok)
    judging_cached = (n_docs * per_doc_in
                      + n_judgments * JUDGE_OUT_TOKENS * judge.output_per_mtok) / 1e6

    second = pb.models[SECOND_JUDGE_MODEL]
    n_second = int(n_judgments * AGREEMENT_SUBSET)
    agreement = (n_second * in_tok * second.input_per_mtok
                 + n_second * JUDGE_OUT_TOKENS * second.output_per_mtok) / 1e6

    return JudgeCostEstimate(
        generation_usd=round(gen, 2),
        judging_usd=round(judging, 2),
        judging_cached_usd=round(judging_cached, 2),
        agreement_usd=round(agreement, 2),
        total_usd=round(gen + judging + agreement, 2),
        total_cached_usd=round(gen + judging_cached + agreement, 2),
        knowledge_version=pb.knowledge_version,
    )


def _require_credentials() -> None:
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise JudgeUnavailableError(
            "The summarization judge makes real API calls and needs ANTHROPIC_API_KEY "
            "(or ANTHROPIC_AUTH_TOKEN) in the environment. Demo mode ships the protocol "
            "and the cost estimate only; run `python -m faregate judge --estimate` to see "
            "the price before committing."
        )


def _load_docs() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATASET_PATH.read_text().splitlines() if line.strip()]


def _client() -> Any:
    import anthropic

    return anthropic.Anthropic()


def _judge_one(client: Any, rubric: str, doc: str, summary: str, model: str) -> dict[str, Any]:
    """One judgment. Rubric+doc form the cached prefix; summary varies."""
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=[{"type": "text", "text": rubric}],
        output_config={"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": f"Source document:\n{doc}",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": f"Candidate summary to score:\n{summary}"},
            ],
        }],
    )
    text = next(b.text for b in response.content if b.type == "text")
    return dict(json.loads(text))


def _summarize_one(client: Any, doc: str, model: str) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": ("Summarize this incident report in under 80 words. Include the service, "
                        "severity, duration, root cause, mitigation, and the follow-up action "
                        f"with its owner.\n\n{doc}"),
        }],
    )
    return str(next(b.text for b in response.content if b.type == "text"))


def run(client: Any | None = None, n_docs: int | None = None) -> dict[str, Any]:
    """Generate summaries, judge them, and write results.

    `client` is injectable for tests; when None, credentials are required
    and a real Anthropic client is constructed.
    """
    if client is None:
        _require_credentials()
        client = _client()
    rubric = RUBRIC_PATH.read_text()
    docs = _load_docs()[: n_docs or None]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "summarization_judgments.jsonl"
    per_model_scores: dict[str, list[float]] = {m: [] for m in GEN_CANDIDATES}
    with out_path.open("w") as f:
        for doc in docs:
            for model in GEN_CANDIDATES:
                summary = _summarize_one(client, doc["text"], model)
                scores = _judge_one(client, rubric, doc["text"], summary, JUDGE_MODEL)
                quality = sum(int(scores[k]) for k in
                              ("coverage", "faithfulness", "concision", "actionability")) / 20
                per_model_scores[model].append(quality)
                f.write(json.dumps({"doc_id": doc["id"], "model": model,
                                    "summary": summary, "scores": scores,
                                    "quality": quality}) + "\n")
    from faregate.taskevals import _bootstrap_mean

    summary_stats = {
        m: dict(zip(("quality", "ci_low", "ci_high"), _bootstrap_mean(v)))
        for m, v in per_model_scores.items() if v
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary_stats, indent=2))
    return summary_stats
