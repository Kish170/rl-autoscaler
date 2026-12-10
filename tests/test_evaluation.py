"""Reference policy checks. Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
from autoscaler.config import EnvConfig, calibrated
from autoscaler.evaluation import reference_policies, run_reference
from autoscaler.policies import StaticPolicy
from autoscaler.trace import Trace


def test_reference_policies_are_sized_and_tuned_from_the_calibration():
    cfg = EnvConfig()
    policies = {policy.name: policy for policy in reference_policies(cfg)}
    assert list(policies) == ["static_avg", "static_best", "static_peak", "hpa_default", "hpa_tuned", "hpa_tuned_pm1"]
    for name in ("static_avg", "static_best", "static_peak"):
        assert policies[name].n == calibrated("sizing", name, None)
    assert policies["hpa_tuned"].target == calibrated("hpa", "target", None)
    assert policies["hpa_tuned"].window == calibrated("hpa", "stabilization_s", None) // cfg.sim.decision_interval_s
    assert policies["hpa_tuned_pm1"].max_step == 1 and policies["hpa_default"].target == 0.8


def test_static_fleet_is_warm_from_the_start():
    rng = np.random.default_rng(0)
    n = rng.poisson(2 * 3600)
    trace = Trace(pd.Timestamp("2024-05-10", tz="UTC"), np.sort(rng.uniform(0, 3600, n)),
                  rng.integers(100, 2000, n), rng.integers(1, 30, n))
    cfg = EnvConfig()
    cfg.episode_s = 3600
    # 3 replicas for one hour, all warm at the start: no scaling and no cold-start time to pay for
    metrics = run_reference(trace, cfg, StaticPolicy(3), 0)
    assert metrics["churn"] == 0
    assert np.isclose(metrics["replica_minutes"], 3 * 60)
