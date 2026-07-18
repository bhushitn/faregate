"""Task-class quality evaluation harness.

The harness (datasets, scoring, bootstrap CIs, the Responder interface) is
real and unit-tested. What answers the eval is pluggable:

* Production: an API-backed responder per candidate model (needs keys).
* Demo mode: SimulatedResponder, which answers deterministically with a
  per-model competence parameter.

DEMO-MODE DISCLOSURE: demo quality numbers are ILLUSTRATIVE. Competence
parameters below are assumptions chosen to exercise the pipeline (they make
frontier models score higher than small ones); they are not measurements of
real models. Swap in an API responder to measure for real. This is stated
in the README and the deck's honest slide.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from faregate.evaluation import bootstrap_ci

EVAL_DIR = Path("data/evals")

# Illustrative per-model competence: probability of a correct answer per
# item (classification) or per field (extraction). Assumptions, not
# measurements. The spread encodes the pattern the product thesis rests on:
# small models nearly saturate trivial classification, while harder
# extraction separates the tiers.
DEMO_COMPETENCE: dict[str, dict[str, float]] = {
    "claude-opus-4-8":  {"classification": 0.99, "extraction": 0.97},
    "claude-sonnet-5":  {"classification": 0.985, "extraction": 0.95},
    "grok-4-5":         {"classification": 0.98, "extraction": 0.93},
    "grok-4-3":         {"classification": 0.97, "extraction": 0.91},
    "claude-haiku-4-5": {"classification": 0.99, "extraction": 0.90},
    "grok-build-0-1":   {"classification": 0.90, "extraction": 0.82},
}

CANDIDATES = list(DEMO_COMPETENCE)


@dataclass(frozen=True)
class EvalScore:
    model: str
    task: str
    quality: float
    ci_low: float
    ci_high: float
    n: int


class Responder(Protocol):
    def classify(self, text: str, labels: list[str]) -> str: ...
    def extract(self, text: str, fields: list[str]) -> dict[str, str]: ...


class SimulatedResponder:
    """Deterministic demo responder: correct with probability = competence.

    Determinism: a sha256 over (model, item id) drives the coin flip, so
    results are stable across runs and machines with no RNG state.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self.competence = DEMO_COMPETENCE[model]

    def _roll(self, item_id: str, task: str) -> bool:
        h = hashlib.sha256(f"{self.model}:{task}:{item_id}".encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64 < self.competence[task]

    def classify(self, item: dict[str, object], labels: list[str]) -> str:
        if self._roll(str(item["id"]), "classification"):
            return str(item["label"])
        wrong = [x for x in labels if x != item["label"]]
        idx = int(hashlib.sha256(str(item["id"]).encode()).hexdigest(), 16) % len(wrong)
        return wrong[idx]

    def extract(self, item: dict[str, object], fields: list[str]) -> dict[str, str]:
        gold = dict(item["gold"])  # type: ignore[call-overload]
        out: dict[str, str] = {}
        for f in fields:
            if self._roll(f"{item['id']}:{f}", "extraction"):
                out[f] = str(gold[f])
            # else: field dropped, the common real extraction failure
        return out


def _load(name: str) -> list[dict[str, object]]:
    path = EVAL_DIR / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def eval_classification(model: str) -> EvalScore:
    items = _load("classification")
    labels = sorted({str(r["label"]) for r in items})
    responder = SimulatedResponder(model)
    hits = [responder.classify(r, labels) == r["label"] for r in items]
    point, lo, hi = bootstrap_ci(hits)
    return EvalScore(model, "classification", point, lo, hi, len(items))


def eval_extraction(model: str) -> EvalScore:
    """Micro-F1 over fields; bootstrap resamples documents."""
    items = _load("extraction")
    responder = SimulatedResponder(model)
    per_doc_f1: list[float] = []
    for r in items:
        gold = dict(r["gold"])  # type: ignore[call-overload]
        pred = responder.extract(r, list(gold))
        tp = sum(1 for f, v in pred.items() if gold.get(f) == v)
        fp = len(pred) - tp
        fn = len(gold) - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        per_doc_f1.append(f1)
    point, lo, hi = _bootstrap_mean(per_doc_f1)
    return EvalScore(model, "extraction", point, lo, hi, len(items))


def _bootstrap_mean(values: list[float], n_boot: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    import numpy as np

    arr = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_all(task: str, models: list[str] | None = None) -> list[EvalScore]:
    fn = {"classification": eval_classification, "extraction": eval_extraction}[task]
    return [fn(m) for m in (models or CANDIDATES)]
