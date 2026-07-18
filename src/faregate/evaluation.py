"""Retrieval evaluation: precision@k with bootstrap confidence intervals.

Each labeled pair is a question plus its single relevant passage, identified
by (source doc URL, answer substring). A retrieved chunk is relevant if it
comes from the expected doc and contains the substring. With one relevant
passage per query, precision@1 equals the fraction of queries answered by
the top result; precision@k is reported as success@k (relevant passage
appears in the top k), the standard single-gold-passage reading.

Bootstrap: resample queries with replacement (fixed seed), percentile CI.
Complexity: O(B * n) for B resamples over n queries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from faregate.retrieval import Index


@dataclass(frozen=True)
class EvalPair:
    question: str
    doc_url_contains: str
    answer_contains: str


def load_pairs(path: Path) -> list[EvalPair]:
    return [EvalPair(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def _hit(index: Index, pair: EvalPair, k: int) -> bool:
    for _, chunk in index.search(pair.question, k=k):
        if pair.doc_url_contains in chunk.doc_url and pair.answer_contains.lower() in (
            chunk.heading_path + "\n" + chunk.text
        ).lower():
            return True
    return False


def bootstrap_ci(hits: list[bool], n_boot: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    """Return (point estimate, ci_low, ci_high) for a hit-rate vector."""
    arr = np.array(hits, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(index: Index, pairs: list[EvalPair], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for k in ks:
        hits = [_hit(index, p, k) for p in pairs]
        point, lo, hi = bootstrap_ci(hits)
        results[f"precision@{k}"] = {"point": point, "ci_low": lo, "ci_high": hi, "n": len(pairs)}
    return results
