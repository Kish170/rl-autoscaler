"""The reference policies every evaluation compares against, and how one of them runs for a day

    * Static fleets sized for the average weekday, the whole training day and its worst hour
    * The Kubernetes HPA rule with default settings, tuned for this workload, and tuned but limited to one replica
      per decision like the RL agents
    * Every reference policy runs through AutoscalerEnv.run_day, so it is scored exactly like the RL agents
"""
import dataclasses
from .config import EnvConfig, calibrated
from .env import AutoscalerEnv
from .policies import HPAPolicy, StaticPolicy
from .trace import Trace

STATIC_SIZES = ("static_avg", "static_best", "static_peak")
DEFAULT_HPA = {"metric": "prefill_busy", "target": 0.8, "stabilization_s": 300}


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


def run_reference(trace: Trace, cfg: EnvConfig, policy, start_s: float) -> dict:
    """One episode from start_s under a policy that reads the simulator (a reference policy or the oracle)"""
    if isinstance(policy, StaticPolicy):
        # a static fleet is warm all day; starting it at the adaptive policies' initial size would cold-start the rest
        cfg = dataclasses.replace(cfg, sim=dataclasses.replace(cfg.sim, initial_replicas=policy.n))
    return {"start_s": start_s, **AutoscalerEnv(trace, cfg).run_day(policy, start_s)}
