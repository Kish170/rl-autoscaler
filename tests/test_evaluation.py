"""Reference policy checks. Run with:  python -m pytest -q"""
import dataclasses
import numpy as np
import pandas as pd
from autoscaler import calibration
from autoscaler.config import EnvConfig, calibrated
from autoscaler.evaluation import (HPA_CURVE, METRICS, headline_rows, hpa_curve_policies, mismatched_settings, per_day,
                                   reference_policies, run_reference, stale_calibration_sections, summarize)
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


def result_rows(rows) -> pd.DataFrame:
    """Evaluation rows from (family, slo_weight, seed, day, slo_violation_rate); other metrics are 0"""
    frame = pd.DataFrame(rows, columns=["family", "slo_weight", "seed", "day", "slo_violation_rate"])
    return frame.assign(**{metric: 0.0 for metric in METRICS if metric != "slo_violation_rate"})


def test_headline_rows_keep_reference_policies_and_each_family_at_its_weight():
    rows = result_rows([("hpa_tuned", np.nan, np.nan, 5, 0.02), ("ppo", 0.1, 0, 5, 0.03), ("ppo", 1.0, 0, 5, 0.01),
                        ("oracle", 0.032, np.nan, 5, 0.004), ("oracle", 0.1, np.nan, 5, 0.001),
                        (HPA_CURVE, np.nan, np.nan, 5, 0.05)])
    kept = headline_rows(rows, {"ppo": 0.1, "oracle": 0.032})
    assert list(zip(kept.family, kept.slo_weight.fillna(-1))) == [("hpa_tuned", -1), ("ppo", 0.1), ("oracle", 0.032)]


def test_summary_averages_each_seed_over_the_days_before_the_interval():
    # seed 0 averages (0.02 + 0.04) / 2 = 0.03 and seed 1 (0.06 + 0.08) / 2 = 0.07: mean 0.05, sample std 0.04 / sqrt 2,
    # so the half-width is 12.706 x std / sqrt 2 = 12.706 x 0.02; hpa_tuned is one deterministic run with no interval
    rows = result_rows([("ppo", 0.1, 0, 5, 0.02), ("ppo", 0.1, 0, 6, 0.04), ("ppo", 0.1, 1, 5, 0.06),
                        ("ppo", 0.1, 1, 6, 0.08), ("hpa_tuned", np.nan, np.nan, 5, 0.01),
                        ("hpa_tuned", np.nan, np.nan, 6, 0.03)])
    summary = summarize(rows)
    assert np.isclose(summary.loc["ppo", "slo_violation_rate"], 0.05)
    assert np.isclose(summary.loc["ppo", "slo_violation_rate_ci95"], 12.706 * 0.02)
    assert summary.loc["ppo", "seeds"] == 2 and summary.loc["hpa_tuned", "seeds"] == 1
    assert np.isclose(summary.loc["hpa_tuned", "slo_violation_rate"], 0.02)
    assert np.isnan(summary.loc["hpa_tuned", "slo_violation_rate_ci95"])
    assert np.isclose(per_day(rows).loc[("ppo", 5), "slo_violation_rate"], 0.04)


def test_hpa_curve_covers_every_searched_target_with_the_tuned_window():
    cfg = EnvConfig()
    curve = hpa_curve_policies(cfg)
    metric = calibrated("hpa", "metric", None)
    assert [policy.target for policy in curve] == calibrated("hpa", "targets_searched", None)[metric]
    assert {policy.window for policy in curve} == {calibrated("hpa", "stabilization_s", None) // cfg.sim.decision_interval_s}
    assert all(policy.name.startswith(HPA_CURVE) for policy in curve)
