"""The reference policies every evaluation compares against, and how one of them runs for a day

    * Static fleets sized for the average weekday, the whole training day and its worst hour
    * The Kubernetes HPA rule with default settings, tuned for this workload, and tuned but limited to one replica
      per decision like the RL agents
    * For the trade-off curves, the tuned HPA at every target its tuning searched
    * Every reference policy runs through AutoscalerEnv.run_day, so it is scored exactly like the RL agents
    * Checks that the calibration and every trained agent match the setup being evaluated
    * Summarizes results with the training seed as the unit: each seed is averaged over the days first, then the
      seeds give a mean and a 95% interval
"""
import dataclasses
import math
import pandas as pd
from . import calibration
from .config import EnvConfig, calibrated
from .env import AutoscalerEnv
from .fixed_fleet import calibration_stamp
from .policies import HPAPolicy, StaticPolicy
from .trace import Trace

STATIC_SIZES = ("static_avg", "static_best", "static_peak")
METRICS = ["slo_violation_rate", "worst_hour_violation_rate", "p95_ttft_s", "p95_tpot_s", "p95_e2e_s",
           "replica_minutes", "churn"]
# two-sided 95% Student-t critical values by degrees of freedom: with 3-5 seeds a normal approximation is too narrow
T_CRITICAL_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
DEFAULT_HPA = {"metric": "prefill_busy", "target": 0.8, "stabilization_s": 300}
HPA_CURVE = "hpa_curve"
VARIANT_SETTINGS = ("sim.cold_start_s", "sim.service.time_scale", "reward.slo_weight")


def reference_policies(cfg: EnvConfig) -> list:
    """Every reference policy, sized and tuned from the calibration"""
    policies = []
    for name in STATIC_SIZES:
        n = calibrated("sizing", name, None)
        if n is None:
            raise RuntimeError("no calibrated static sizes; run scripts/size_statics.py first")
        static = StaticPolicy(n)
        static.name = name
        policies.append(static)

    tuned = {key: calibrated("hpa", key, None) for key in ("metric", "target", "stabilization_s")}
    if None in tuned.values():
        raise RuntimeError("no tuned HPA settings; run scripts/tune_hpa.py first")
    delta_t = cfg.sim.decision_interval_s
    return policies + [
        HPAPolicy(**DEFAULT_HPA, decision_interval_s=delta_t, name="hpa_default"),
        HPAPolicy(**tuned, decision_interval_s=delta_t, name="hpa_tuned"),
        HPAPolicy(**tuned, decision_interval_s=delta_t, max_step=1, name="hpa_tuned_pm1"),
    ]


def hpa_curve_policies(cfg: EnvConfig) -> list[HPAPolicy]:
    """The tuned HPA (its metric and scale-down window) at every target the tuning searched"""
    metric, window_s = calibrated("hpa", "metric", None), calibrated("hpa", "stabilization_s", None)
    targets = calibrated("hpa", "targets_searched", {}).get(metric)
    if targets is None:
        raise RuntimeError("the hpa calibration section has no searched targets; rerun scripts/tune_hpa.py")
    return [HPAPolicy(metric, target, stabilization_s=window_s, decision_interval_s=cfg.sim.decision_interval_s,
                      name=f"{HPA_CURVE}_{target:g}") for target in targets]


def with_slo_weight(cfg: EnvConfig, slo_weight: float) -> EnvConfig:
    """The same setup with another SLO weight in the reward"""
    return dataclasses.replace(cfg, reward=dataclasses.replace(cfg.reward, slo_weight=slo_weight))


def run_reference(trace: Trace, cfg: EnvConfig, policy, start_s: float) -> dict:
    """One episode from start_s under a policy that reads the simulator (a reference policy or the oracle)"""
    if isinstance(policy, StaticPolicy):
        # a static fleet is warm all day; starting it at the adaptive policies' initial size would cold-start the rest
        cfg = dataclasses.replace(cfg, sim=dataclasses.replace(cfg.sim, initial_replicas=policy.n))
    return {"start_s": start_s, **AutoscalerEnv(trace, cfg).run_day(policy, start_s)}


def stale_calibration_sections(cfg: EnvConfig) -> list[str]:
    """Calibration sections an evaluation reads that were measured with other code, SLO threshold or fleet limits"""
    expected = {"sizing": calibration_stamp(cfg.sim, with_fleet_limits=False),
                "hpa": calibration_stamp(cfg.sim), "reward": calibration_stamp(cfg.sim)}
    return [section for section, stamp in expected.items() if not calibration.matches(section, stamp)]


def flatten(settings: dict, prefix: str = "") -> dict:
    """Nested settings as one level of dotted keys, e.g. {"sim": {"max_replicas": 28}} -> {"sim.max_replicas": 28}"""
    flat = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def mismatched_settings(trained_env: dict, cfg: EnvConfig) -> list[str]:
    """Environment settings an agent was trained with that differ from the evaluation's, other than deliberate variants"""
    current = flatten(dataclasses.asdict(cfg))
    return [key for key, value in flatten(trained_env).items()
            if key not in VARIANT_SETTINGS and current.get(key) != value]


def headline_rows(rows: pd.DataFrame, headline_weights: dict[str, float]) -> pd.DataFrame:
    """The reference policies' rows plus each agent's and oracle's rows at its headline SLO weight"""
    reference = rows.slo_weight.isna() & (rows.family != HPA_CURVE)
    return rows[reference | (rows.family.map(headline_weights) == rows.slo_weight)]


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """Per policy family: each seed averaged over the days, then the mean over seeds and its 95% interval half-width

    Reference policies and the oracle have one deterministic run (no seed), so they get no interval
    """
    per_seed = rows.groupby(["family", "seed"], dropna=False)[METRICS].mean()
    by_family = per_seed.groupby("family")
    seeds = by_family.size()
    if seeds.max() - 1 > max(T_CRITICAL_95):
        raise ValueError(f"{seeds.max()} seeds is more than the t table covers; extend T_CRITICAL_95")
    t_over_root_n = seeds.map(lambda n: T_CRITICAL_95.get(n - 1, math.nan) / math.sqrt(n))
    half_width = by_family.std().mul(t_over_root_n, axis=0)
    return by_family.mean().join(half_width.add_suffix("_ci95")).assign(seeds=seeds)


def per_day(rows: pd.DataFrame) -> pd.DataFrame:
    """Per policy family and day, the mean over seeds"""
    return rows.groupby(["family", "day"])[METRICS].mean()
