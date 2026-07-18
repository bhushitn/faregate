"""Synthetic inference log generator.

Produces a deterministic, multi-provider workload trace with five waste
patterns injected at known rates so the analysis engine can be validated
against ground truth. Schema and distribution assumptions are documented in
data/SYNTHETIC.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 42
N_DAYS = 60
START_EPOCH_S = 1_779_408_000  # 2026-05-22 UTC; fixed so output is fully deterministic

# (team, task, model, calls/day, prompt lognormal (mu, sigma), completion (mu, sigma))
# Waste patterns are injected via the model choice and flags below.
@dataclass(frozen=True)
class Workload:
    team: str
    task: str
    model: str
    provider: str
    calls_per_day: int
    prompt_mu: float
    prompt_sigma: float
    completion_mu: float
    completion_sigma: float
    batchable: bool = False
    api_mode: str = "realtime"
    system_prompt_tokens: int = 300
    session_len: int = 1  # >1 => conversational, history accumulates


WORKLOADS: list[Workload] = [
    # WASTE 1: frontier model on a trivial classification task.
    Workload("support", "classification", "claude-opus-4-8", "anthropic", 220,
             np.log(500), 0.4, np.log(12), 0.3, system_prompt_tokens=400),
    # Sane baseline for the same task class, other team.
    Workload("growth", "classification", "claude-haiku-4-5", "anthropic", 180,
             np.log(500), 0.4, np.log(12), 0.3, system_prompt_tokens=400),
    # WASTE 2: batch-eligible summarization run in realtime.
    Workload("data-eng", "summarization", "claude-sonnet-5", "anthropic", 90,
             np.log(6000), 0.5, np.log(500), 0.3, batchable=True),
    # WASTE 3: agent loops with a large shared system prompt, never cached.
    Workload("platform", "agent_loop", "claude-opus-4-8", "anthropic", 35,
             np.log(9000), 0.6, np.log(700), 0.4, system_prompt_tokens=12000,
             session_len=14),
    # WASTE 4: chat with unbounded history growth (no compaction).
    Workload("growth", "chat", "grok-4-5", "xai", 60,
             np.log(1500), 0.4, np.log(250), 0.4, session_len=18),
    # Healthy extraction workload.
    Workload("data-eng", "extraction", "grok-4-3", "xai", 120,
             np.log(2000), 0.4, np.log(300), 0.3),
]

RETRY_STORM_RATE = 0.02  # WASTE 5: share of calls preceded by failed attempts


def generate(out_path: Path, n_days: int = N_DAYS, seed: int = SEED) -> int:
    """Write the synthetic log as JSONL; returns row count.

    Complexity: O(total calls) time and O(1) memory per row (streamed).
    """
    rng = np.random.default_rng(seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    call_id = 0
    n_rows = 0
    with out_path.open("w") as f:

        def emit(row: dict[str, object]) -> None:
            nonlocal n_rows
            f.write(json.dumps(row) + "\n")
            n_rows += 1

        for day in range(n_days):
            for w in WORKLOADS:
                n_sessions = max(1, w.calls_per_day // w.session_len)
                for _ in range(n_sessions):
                    session_id = f"s{call_id:08d}"
                    history = 0.0
                    for turn in range(w.session_len):
                        call_id += 1
                        prompt = float(rng.lognormal(w.prompt_mu, w.prompt_sigma))
                        completion = float(rng.lognormal(w.completion_mu, w.completion_sigma))
                        # Conversational history accumulates un-compacted.
                        prompt_total = int(w.system_prompt_tokens + prompt + history)
                        history += prompt + completion
                        ts = START_EPOCH_S + day * 86400 + int(rng.uniform(0, 86400))
                        base = {
                            "team": w.team, "task": w.task, "provider": w.provider,
                            "model": w.model, "session_id": session_id,
                            "system_prompt_tokens": w.system_prompt_tokens,
                            "system_prompt_hash": f"{w.team}-{w.task}-v1",
                            "api_mode": w.api_mode, "batchable": w.batchable,
                            "cached_read_tokens": 0,
                        }
                        # Retry storm: failed attempts billed before the success.
                        if rng.random() < RETRY_STORM_RATE:
                            n_fail = int(rng.integers(1, 5))
                            for _ in range(n_fail):
                                emit(base | {
                                    "id": f"c{call_id:08d}-r{n_fail}", "ts": ts,
                                    "prompt_tokens": prompt_total,
                                    "completion_tokens": 0,
                                    "latency_ms": int(rng.uniform(30_000, 60_000)),
                                    "status": "error", "retry_of": f"c{call_id:08d}",
                                })
                        emit(base | {
                            "id": f"c{call_id:08d}", "ts": ts,
                            "prompt_tokens": prompt_total,
                            "completion_tokens": int(completion),
                            "latency_ms": int(rng.lognormal(np.log(2500), 0.5)),
                            "status": "ok", "retry_of": None,
                        })
    return n_rows
