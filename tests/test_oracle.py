"""Checks for the perfect-foresight oracle on hand-made violation tables. Run with: python -m pytest -q"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autoscaler.config import EnvConfig, RewardConfig, SimConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.oracle import OraclePolicy, cold_start_intervals, estimate_plan, plan_warm_replicas
from autoscaler.trace import Trace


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


def changes_when_followed(policy: OraclePolicy, initial_replicas: int) -> list[int]:
    """The policy's change in replicas at every decision of its plan, applied to a fleet that follows it exactly"""
    total, changes = initial_replicas, []
    for _ in policy.plan:
        change = policy.act(SimpleNamespace(total_replicas=total, cfg=SimpleNamespace(max_replicas=100)))
        total += change
        changes.append(change)
    return changes


def test_oracle_policy_adds_a_cold_start_before_the_plan_needs_the_replica():
    assert changes_when_followed(OraclePolicy(np.array([1, 1, 1, 2, 2, 1]), warmup_intervals=2), 1) == [0, 1, 0, 0, 0, -1]


def test_following_a_pm1_plan_moves_at_most_one_replica_per_decision():
    plan = plan_warm_replicas(spike(8, 4, at=(5,), short_of=4), 1, warmup_intervals=2, reward=RewardConfig(slo_weight=1.0),
                              max_step=1)
    assert set(changes_when_followed(OraclePolicy(plan, warmup_intervals=2), 1)) <= {-1, 0, 1} and plan.max() == 4


def test_replayed_plan_costs_what_the_planner_estimated_on_light_traffic():
    # six 30 s intervals with a 60 s cold start: 9 warm replica-intervals plus 2 warming = 5.5 replica-minutes
    cfg = EnvConfig(episode_s=180)
    cfg.sim.cold_start_s, cfg.sim.initial_replicas, cfg.sim.max_replicas = 60, 1, 3
    trace = Trace(pd.Timestamp("2024-05-13", tz="UTC"), np.array([10.0, 100.0]), np.array([500, 500]), np.array([5, 5]))
    plan = np.array([1, 1, 1, 2, 2, 2])
    replayed = AutoscalerEnv(trace, cfg).run_day(OraclePolicy(plan, warmup_intervals=2), start_s=0)
    expected = estimate_plan(plan, np.zeros((6, 3)), initial_replicas=1, warmup_intervals=2, decision_interval_s=30)
    assert replayed["replica_minutes"] == expected["replica_minutes"] == 5.5


def test_estimate_reads_each_interval_at_its_planned_fleet_size():
    violations = np.array([[10 * t + n for n in (1, 2, 3)] for t in range(4)], dtype=float)  # [interval, fleet size - 1]
    estimate = estimate_plan(np.array([1, 3, 2, 1]), violations, initial_replicas=1, warmup_intervals=1, decision_interval_s=30)
    assert estimate["slo_violations"] == 1 + 13 + 22 + 31


def test_cold_start_rounds_a_partial_interval_up():
    assert cold_start_intervals(SimConfig(cold_start_s=45, decision_interval_s=30)) == 2


def test_oracle_policy_rejects_a_plan_shorter_than_the_episode():
    policy = OraclePolicy(np.array([1, 1]), warmup_intervals=1)
    sim = SimpleNamespace(total_replicas=1, cfg=SimpleNamespace(max_replicas=100))
    for _ in range(2):
        policy.act(sim)
    with pytest.raises(ValueError):
        policy.act(sim)
