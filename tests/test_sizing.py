"""Checks for the static sizing helpers. Run with: python -m pytest -q"""
import numpy as np
import pandas as pd
from autoscaler.config import SimConfig
from autoscaler.sizing import average_load_replicas, smallest_fleet
from autoscaler.trace import DAY_S, Trace


def test_average_load_is_work_per_second_in_replicas():
    # one 2,000-token prompt with an 11-token reply every second for two whole days
    cfg = SimConfig()
    n = 2 * DAY_S
    trace = Trace(pd.Timestamp("2024-05-13", tz="UTC"), np.arange(n, dtype=float), np.full(n, 2000), np.full(n, 11))
    prefill_demand, kv_demand = average_load_replicas(trace, cfg, [0, 1])
    held_s = cfg.service.prefill_s(2000) + 10 * cfg.service.decode_step_s(1, 2005.5)
    assert np.isclose(prefill_demand, cfg.service.prefill_s(2000))
    assert np.isclose(kv_demand, 2011 * held_s / cfg.kv_budget_tokens)


def test_smallest_fleet_must_meet_the_slo_on_every_day():
    fleet_sizes = np.array([1, 2, 3, 4])
    meets_slo = np.array([[False, True, True, True],
                          [False, False, True, True]])
    assert smallest_fleet(meets_slo, fleet_sizes) == 3
    assert smallest_fleet(np.zeros((2, 4), dtype=bool), fleet_sizes) is None
