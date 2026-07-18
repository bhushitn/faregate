"""Open-weight arbitrage: self-hosted Inkling vs closed API, as sensitivity
analysis rather than a single number (ADR 0001; brief requirement).

Flagship scenario verified at build time (2026-07-18) against the Thinking
Machines model card and launch coverage: Inkling, released 2026-07-15 under
Apache 2.0, is a 975B-parameter mixture-of-experts model with ~41B active
parameters and a controllable thinking-effort dial. The NVFP4 (W4A16)
checkpoint runs on 8x NVIDIA H200 (>= 600 GB aggregate VRAM). No official
throughput figures are published, so throughput is an explicit parameter
here, never a claim.

Every economic input is a parameter with the default stated; outputs are
crossover surfaces over (GPU price, utilization), not a verdict.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

HOURS_PER_MONTH = 730.0


@dataclass(frozen=True)
class SelfHostAssumptions:
    """All defaults are stated assumptions, tunable per deployment.

    gpu_hourly_usd: market rate per H200-class GPU-hour (rental figures
        vary widely by provider and commitment; sweep covers the range).
    n_gpus: 8, per the NVFP4 W4A16 deployment note on the model card.
    node_output_tok_s: sustained generation throughput for the 8-GPU node.
        No official figure exists; default is an assumption to be replaced
        with a measured benchmark before any real decision.
    input_output_ratio: prompt tokens processed per output token generated
        (prefill is much cheaper than decode; capacity is decode-bound, so
        capacity is expressed in output tokens and inputs ride along).
    engineering_monthly_usd: fraction of an infra engineer plus on-call.
    utilization: share of wall-clock the node serves useful traffic.
    """

    gpu_hourly_usd: float = 3.50
    n_gpus: int = 8
    node_output_tok_s: float = 1500.0
    input_output_ratio: float = 8.0
    engineering_monthly_usd: float = 12_000.0
    utilization: float = 0.5


@dataclass(frozen=True)
class ApiAssumptions:
    """Blended API price the workload currently pays, from the price book."""

    input_per_mtok: float
    output_per_mtok: float
    input_output_ratio: float = 8.0

    @property
    def blended_per_output_mtok(self) -> float:
        """API dollars per 1M OUTPUT tokens, inputs riding along at the ratio."""
        return self.output_per_mtok + self.input_output_ratio * self.input_per_mtok


@dataclass(frozen=True)
class ScenarioResult:
    monthly_selfhost_usd: float
    node_capacity_output_mtok_month: float
    selfhost_per_output_mtok: float
    api_per_output_mtok: float
    crossover_output_mtok_month: float | None
    assumptions: dict[str, Any] = field(default_factory=dict)


def scenario(sh: SelfHostAssumptions, api: ApiAssumptions) -> ScenarioResult:
    """Single-node scenario: at what monthly volume does self-hosting win?

    Crossover solves selfhost_fixed = volume * api_blended for volume, valid
    up to one node's capacity; None when even a full node never beats the
    API (fixed cost exceeds API cost of the entire capacity).
    """
    monthly_fixed = sh.gpu_hourly_usd * sh.n_gpus * HOURS_PER_MONTH + sh.engineering_monthly_usd
    capacity = sh.node_output_tok_s * 3600 * HOURS_PER_MONTH * sh.utilization / 1e6
    api_blended = api.blended_per_output_mtok
    crossover = monthly_fixed / api_blended if api_blended > 0 else None
    if crossover is not None and crossover > capacity:
        crossover = None  # one node cannot reach break-even volume
    return ScenarioResult(
        monthly_selfhost_usd=round(monthly_fixed, 2),
        node_capacity_output_mtok_month=round(capacity, 1),
        selfhost_per_output_mtok=round(monthly_fixed / capacity, 2) if capacity else float("inf"),
        api_per_output_mtok=round(api_blended, 2),
        crossover_output_mtok_month=round(crossover, 1) if crossover is not None else None,
        assumptions={**asdict(sh), **asdict(api)},
    )


def sensitivity(
    api: ApiAssumptions,
    gpu_hourly_grid: tuple[float, ...] = (2.0, 3.5, 5.0, 8.0),
    utilization_grid: tuple[float, ...] = (0.2, 0.35, 0.5, 0.7, 0.9),
    base: SelfHostAssumptions = SelfHostAssumptions(),
) -> dict[str, Any]:
    """Crossover surface over GPU price and utilization.

    Complexity O(len(grid_a) * len(grid_b)); each cell is a closed-form
    scenario, so the full surface is effectively free to recompute live.
    """
    from dataclasses import replace

    rows = []
    for gpu in gpu_hourly_grid:
        for util in utilization_grid:
            r = scenario(replace(base, gpu_hourly_usd=gpu, utilization=util), api)
            rows.append(
                {
                    "gpu_hourly_usd": gpu,
                    "utilization": util,
                    "crossover_output_mtok_month": r.crossover_output_mtok_month,
                    "selfhost_per_output_mtok": r.selfhost_per_output_mtok,
                }
            )
    return {
        "scenario": "self-hosted Inkling (NVFP4, 8x H200-class) vs current API workload",
        "api_per_output_mtok": api.blended_per_output_mtok,
        "base_assumptions": asdict(base),
        "surface": rows,
        "reading": (
            "crossover_output_mtok_month is the monthly output-token volume (MTok) above "
            "which one self-hosted node is cheaper than the API at that GPU price and "
            "utilization; null means a single node never breaks even under those inputs."
        ),
    }
