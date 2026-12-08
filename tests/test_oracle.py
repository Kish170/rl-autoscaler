"""Checks for the perfect-foresight oracle on hand-made violation tables. Run with: python -m pytest -q"""
import numpy as np
import pytest

from autoscaler.config import RewardConfig
from autoscaler.oracle import plan_warm_replicas


def spike(n_intervals: int, n_sizes: int, at: tuple[int, ...], short_of: int) -> np.ndarray:
    """Violation table that is zero except 100 violations at intervals `at` with fewer than `short_of` replicas"""
    violations = np.zeros((n_intervals, n_sizes))
    violations[list(at), :short_of - 1] = 100
    return violations


def test_oracle_adds_a_replica_as_early_as_the_cold_start_allows_and_removes_it_after():
    # a replica added at decision 0 is warm at interval 2; it costs 2 (cold start) + 1 (serving) + 1 (churn) against 100
    plan = plan_warm_replicas(spike(6, 3, at=(2,), short_of=2), 1, warmup_intervals=2, reward=RewardConfig(slo_weight=1.0))
    assert list(plan) == [1, 1, 2, 1, 1, 1]


def test_oracle_ignores_a_spike_cheaper_than_the_cold_start_it_needs():
    # 3 violations < 2 (cold start) + 1 (serving) + 1 (churn), but > 2 without the cold start
    plan = plan_warm_replicas(spike(6, 3, at=(3,), short_of=2), 1, warmup_intervals=2, reward=RewardConfig(slo_weight=0.03))
    assert list(plan) == [1] * 6


def test_oracle_cannot_add_capacity_before_the_first_cold_start_ends():
    plan = plan_warm_replicas(spike(6, 3, at=(1,), short_of=2), 1, warmup_intervals=2, reward=RewardConfig(slo_weight=1.0))
    assert list(plan) == [1] * 6


def test_oracle_keeps_a_replica_through_a_short_lull_when_churn_costs_more():
    # staying at 2 costs 3 (serving) + 4 (churn); dipping between the spikes costs 2 (serving) + 8 (churn)
    plan = plan_warm_replicas(spike(6, 3, at=(1, 3), short_of=2), 1, warmup_intervals=0,
                              reward=RewardConfig(slo_weight=1.0, churn_weight=2.0))
    assert list(plan) == [1, 2, 2, 2, 1, 1]


def test_oracle_pm1_ramps_one_replica_per_interval():
    violations = spike(6, 3, at=(4,), short_of=3)
    reward = RewardConfig(slo_weight=1.0)
    free = plan_warm_replicas(violations, 1, warmup_intervals=1, reward=reward)
    pm1 = plan_warm_replicas(violations, 1, warmup_intervals=1, reward=reward, max_step=1)
    assert list(free) == [1, 1, 1, 1, 3, 1]
    assert list(pm1) == [1, 1, 1, 2, 3, 2]


def test_oracle_rejects_a_start_outside_the_table():
    with pytest.raises(ValueError):
        plan_warm_replicas(np.zeros((3, 3)), initial_replicas=5, warmup_intervals=1, reward=RewardConfig())
