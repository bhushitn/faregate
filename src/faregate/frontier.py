"""Cost-quality frontier and quality-gated recommendations (ADR 0001 D5).

Never "cheapest": the recommendation is the cheapest Pareto-frontier
candidate whose quality CI lower bound clears the task-class bar (incumbent
quality minus an explicit tolerance). Every recommendation carries the
measured quality delta next to the dollar delta and the knowledge version.

Complexity: pareto() is O(n log n) (sort by cost, sweep max quality);
space O(n).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from faregate.pricebook import PriceBook
from faregate.taskevals import EvalScore

DEFAULT_TOLERANCE = 0.03  # absolute quality points conceded, at most


@dataclass(frozen=True)
class CandidatePoint:
    model: str
    cost_per_1k_calls: float
    quality: float
    ci_low: float
    ci_high: float


def task_token_profile(df: pd.DataFrame, task: str) -> tuple[float, float]:
    """Mean (prompt, completion) tokens per call for a task class, from logs."""
    sub = df[(df["task"] == task) & (df["status"] == "ok")]
    if sub.empty:
        raise ValueError(f"no log rows for task {task!r}")
    return float(sub["prompt_tokens"].mean()), float(sub["completion_tokens"].mean())


def cost_per_1k(pb: PriceBook, model: str, prompt_tok: float, completion_tok: float) -> float:
    mp = pb.models[model]
    per_call = (prompt_tok * mp.input_per_mtok + completion_tok * mp.output_per_mtok) / 1e6
    return per_call * 1000


def build_points(
    pb: PriceBook, scores: list[EvalScore], prompt_tok: float, completion_tok: float
) -> list[CandidatePoint]:
    return [
        CandidatePoint(
            model=s.model,
            cost_per_1k_calls=round(cost_per_1k(pb, s.model, prompt_tok, completion_tok), 4),
            quality=s.quality,
            ci_low=s.ci_low,
            ci_high=s.ci_high,
        )
        for s in scores
        if s.model in pb.models
    ]


def pareto(points: list[CandidatePoint]) -> list[CandidatePoint]:
    """Candidates not dominated: no other point is both cheaper and better."""
    frontier: list[CandidatePoint] = []
    best_quality = float("-inf")
    for p in sorted(points, key=lambda p: (p.cost_per_1k_calls, -p.quality)):
        if p.quality > best_quality:
            frontier.append(p)
            best_quality = p.quality
    return frontier


def recommend(
    points: list[CandidatePoint],
    incumbent_model: str,
    pb: PriceBook,
    task: str,
    monthly_calls: float,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Cheapest frontier candidate whose CI lower bound clears the bar."""
    by_model = {p.model: p for p in points}
    if incumbent_model not in by_model:
        raise ValueError(f"incumbent {incumbent_model!r} not among evaluated candidates")
    incumbent = by_model[incumbent_model]
    bar = incumbent.quality - tolerance
    eligible = [p for p in pareto(points) if p.ci_low >= bar]
    if not eligible:
        pick = incumbent
    else:
        pick = min(eligible, key=lambda p: p.cost_per_1k_calls)
        if pick.cost_per_1k_calls >= incumbent.cost_per_1k_calls:
            pick = incumbent
    monthly_delta = (incumbent.cost_per_1k_calls - pick.cost_per_1k_calls) * monthly_calls / 1000
    return {
        "task": task,
        "incumbent": incumbent.model,
        "recommended": pick.model,
        "action": "keep" if pick.model == incumbent.model else "substitute",
        "quality_bar": round(bar, 4),
        "quality_incumbent": round(incumbent.quality, 4),
        "quality_recommended": round(pick.quality, 4),
        "quality_recommended_ci": [round(pick.ci_low, 4), round(pick.ci_high, 4)],
        "quality_delta": round(pick.quality - incumbent.quality, 4),
        "cost_per_1k_incumbent": incumbent.cost_per_1k_calls,
        "cost_per_1k_recommended": pick.cost_per_1k_calls,
        "monthly_dollar_delta": round(monthly_delta, 2),
        "monthly_calls": int(monthly_calls),
        "knowledge_version": pb.knowledge_version,
        "knowledge_as_of": pb.knowledge_as_of,
        "note": "demo-mode quality scores are illustrative (see taskevals.py disclosure)",
    }
