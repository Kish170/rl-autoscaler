"""Run the reference policies over one or more days of a trace and print the metrics

Usage:
    * python scripts/run_baselines.py data/processed/code.parquet --days 5 6
    * python scripts/run_baselines.py data/processed/code.parquet --days 5 --cold-start 300 --load-scale 2

Notes:
    * --days are 0-based indices
"""
import argparse
import dataclasses
from pathlib import Path
import pandas as pd
from autoscaler.config import EnvConfig, calibrated
from autoscaler.env import AutoscalerEnv
from autoscaler.policies import HPAPolicy, StaticPolicy
from autoscaler.trace import load_trace


def run_policy(trace, cfg: EnvConfig, policy, start_s: float) -> dict:
    if isinstance(policy, StaticPolicy):
        cfg = dataclasses.replace(cfg, sim=dataclasses.replace(cfg.sim, initial_replicas=policy.n))
    env = AutoscalerEnv(trace, cfg)
    env.reset(options={"start_s": start_s})
    policy.reset()
    total_reward, info = 0.0, {}
    while True:
        _, r, terminated, truncated, info = env.apply_delta(policy.act(env.sim))
        total_reward += r
        if terminated or truncated:
            break
    return {"policy": policy.name, "start_s": start_s, "return": total_reward, **info["episode_metrics"]}


def reference_policies(cfg: EnvConfig) -> list:
    """Static average and peak, default HPA, tuned HPA and tuned HPA limited to one replica per decision"""
    delta_t = cfg.sim.decision_interval_s
    tuned = dict(metric=calibrated("hpa", "metric", "prefill_busy"), target=calibrated("hpa", "target", 0.8),
                 stabilization_s=calibrated("hpa", "stabilization_s", 300), decision_interval_s=delta_t)
    return [
        StaticPolicy(cfg.sim.initial_replicas),
        StaticPolicy(cfg.sim.max_replicas),
        HPAPolicy("prefill_busy", target=0.8, decision_interval_s=delta_t, name="hpa_default"),
        HPAPolicy(**tuned, name="hpa_tuned"),
        HPAPolicy(**tuned, max_step=1, name="hpa_tuned_pm1"),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--days", type=int, nargs="+", default=[0])
    parser.add_argument("--cold-start", type=int, default=None)
    parser.add_argument("--max-replicas", type=int, default=None)
    parser.add_argument("--load-scale", type=float, default=1.0, help="multiply arrival volume (e.g. 2.0 if the trace is too light)")
    parser.add_argument("--time-scale", type=float, default=1.0, help="multiply all service times (robustness: 0.75 / 1.25)")
    parser.add_argument("--out", default="results/baselines.csv")
    args = parser.parse_args()

    trace = load_trace(args.trace)
    if args.load_scale != 1.0:
        trace = trace.scaled(args.load_scale)
    cfg = EnvConfig()
    if args.cold_start is not None:
        cfg.sim.cold_start_s = args.cold_start
    if args.max_replicas is not None:
        cfg.sim.max_replicas = args.max_replicas
    cfg.sim.service.time_scale = args.time_scale

    starts = trace.day_starts() or [0]
    policies = reference_policies(cfg)
    rows = [run_policy(trace, cfg, pol, starts[d]) for d in args.days for pol in policies]
    df = pd.DataFrame(rows)
    summary = df.groupby("policy").mean(numeric_only=True).drop(columns="start_s")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nper-episode results -> {args.out}")


if __name__ == "__main__":
    main()
