"""Arbitrage scenario math against hand-computed values."""

import pytest

from faregate.arbitrage import ApiAssumptions, SelfHostAssumptions, scenario, sensitivity


def test_crossover_hand_computed() -> None:
    sh = SelfHostAssumptions(
        gpu_hourly_usd=2.0, n_gpus=8, node_output_tok_s=1000.0,
        engineering_monthly_usd=10_000.0, utilization=0.5,
    )
    api = ApiAssumptions(input_per_mtok=1.0, output_per_mtok=10.0, input_output_ratio=5.0)
    r = scenario(sh, api)
    # fixed = 2*8*730 + 10000 = 21,680; blended = 10 + 5*1 = 15/MTok out
    assert r.monthly_selfhost_usd == pytest.approx(21_680.0)
    assert r.api_per_output_mtok == pytest.approx(15.0)
    # capacity = 1000 tok/s * 3600 * 730 * 0.5 / 1e6 = 1,314 MTok
    assert r.node_capacity_output_mtok_month == pytest.approx(1314.0)
    # crossover = 21,680 / 15 = 1,445.3 MTok > capacity 1,314 -> unreachable
    assert r.crossover_output_mtok_month is None


def test_crossover_reachable_at_higher_utilization() -> None:
    sh = SelfHostAssumptions(
        gpu_hourly_usd=2.0, n_gpus=8, node_output_tok_s=1000.0,
        engineering_monthly_usd=10_000.0, utilization=0.9,
    )
    api = ApiAssumptions(input_per_mtok=1.0, output_per_mtok=10.0, input_output_ratio=5.0)
    r = scenario(sh, api)
    assert r.crossover_output_mtok_month == pytest.approx(1445.3, abs=0.1)


def test_sensitivity_surface_shape_and_monotonicity() -> None:
    api = ApiAssumptions(input_per_mtok=2.0, output_per_mtok=20.0)
    s = sensitivity(api, gpu_hourly_grid=(2.0, 8.0), utilization_grid=(0.5, 0.9))
    assert len(s["surface"]) == 4
    at = {(r["gpu_hourly_usd"], r["utilization"]): r for r in s["surface"]}
    # Pricier GPUs -> higher (or unreachable) crossover volume.
    lo = at[(2.0, 0.9)]["crossover_output_mtok_month"]
    hi = at[(8.0, 0.9)]["crossover_output_mtok_month"]
    assert lo is not None
    assert hi is None or hi > lo
