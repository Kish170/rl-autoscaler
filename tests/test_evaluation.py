"""Reference policy checks. Run with:  python -m pytest -q"""
import dataclasses
import numpy as np
import pandas as pd
from autoscaler import calibration
from autoscaler.config import EnvConfig, calibrated
from autoscaler.evaluation import mismatched_settings, reference_policies, run_reference, stale_calibration_sections
from autoscaler.fixed_fleet import calibration_stamp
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


def test_calibration_goes_stale_when_the_slo_changes(tmp_path, monkeypatch):
    cfg = EnvConfig()
    monkeypatch.setattr(calibration, "PATH", tmp_path / "calibration.json")
    calibration.update("sizing", {"stamp": calibration_stamp(cfg.sim, with_fleet_limits=False)})
    for section in ("hpa", "reward"):
        calibration.update(section, {"stamp": calibration_stamp(cfg.sim)})
    assert stale_calibration_sections(cfg) == []
    cfg.sim.slo_ttft_s += 0.5
    assert stale_calibration_sections(cfg) == ["sizing", "hpa", "reward"]


def test_agent_settings_check_ignores_only_the_deliberate_variants():
    cfg = EnvConfig()
    trained = dataclasses.asdict(cfg)
    trained["sim"]["cold_start_s"], trained["sim"]["service"]["time_scale"], trained["reward"]["slo_weight"] = 300, 1.25, 3.2
    assert mismatched_settings(trained, cfg) == []
    trained["sim"]["max_replicas"] = 20
    trained["sim"]["service"]["prefill_c1_s"] += 1e-6
    trained["reward"]["churn_weight"] = 1.0
    assert mismatched_settings(trained, cfg) == ["sim.max_replicas", "sim.service.prefill_c1_s", "reward.churn_weight"]
