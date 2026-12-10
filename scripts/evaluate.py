"""Evaluate every policy on held-out days: reference rules, the oracle and every trained RL run

    * Reference policies: static fleets (average, best, peak) and the default, tuned and tuned one-replica HPA,
      plus the tuned HPA at every target its tuning searched, for the trade-off curves
    * Oracle: perfect-foresight plans (free jumps and one replica per decision) at every calibrated SLO weight and
      every SLO weight an agent was trained with; skipped if the fixed-fleet cache is missing or stale
    * Agents: every run found in --agent-dirs (files written by train_qlearning.py and train_ppo.py); PPO uses the
      checkpoint that did best on the validation day when there is one
    * Each RL and oracle episode is scored with its own SLO weight, so "return" only compares runs at the same weight;
      compare policies on slo_violation_rate and replica_minutes
    * Once headline SLO weights are chosen (scripts/choose_headline.py), also writes the main results table: each
      policy at its headline weight, with the training seed as the statistical unit, and a per-day breakdown. Not
      for the validation day, which only chooses; ablation and transfer runs get their own table, named by --out

Usage:
    * python scripts/evaluate.py data/processed/code.parquet
    * python scripts/evaluate.py data/processed/conv.parquet --out results/eval_conv.csv   (RQ3 transfer, weekdays)
    * python scripts/evaluate.py data/processed/conv.parquet --days 0 6 --out results/eval_conv_weekend.csv
    * python scripts/evaluate.py data/processed/code.parquet --cold-start 300 --out results/eval_cold300.csv
    * python scripts/evaluate.py data/processed/code.parquet --time-scale 1.25 --out results/eval_ts1.25.csv

Notes:
    * --days are 0-based; they default to the code trace's test days, and for any other trace (the transfer test) to
      all of its weekdays; its weekend days are a separate run
    * Writes one row per policy, seed and day to --out; the main table goes to <out>_summary.csv and the per-day
      breakdown to <out>_per_day.csv
"""
import argparse
import dataclasses
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from agents.ppo import PPOAgent
from agents.qlearning import QLearningAgent, QLearningConfig
from autoscaler import calibration
from autoscaler.config import TEST_DAYS, VALIDATION_DAY, EnvConfig, calibrated
from autoscaler.env import AutoscalerEnv
from autoscaler.evaluation import (HPA_CURVE, METRICS, headline_rows, hpa_curve_policies, mismatched_settings, per_day,
                                   reference_policies, run_reference, stale_calibration_sections, summarize)
from autoscaler.fixed_fleet import calibration_stamp, load_cache, run_in_parallel
from autoscaler.oracle import OraclePolicy, cold_start_intervals, plan_warm_replicas
from autoscaler.trace import DAY_S, Trace, load_trace_compact

ORACLES = {"oracle": None, "oracle_pm1": 1}
REPO = Path(__file__).resolve().parents[1]
AGENT_KINDS = ("qlearning", "ppo")


def with_slo_weight(cfg: EnvConfig, slo_weight: float) -> EnvConfig:
    return dataclasses.replace(cfg, reward=dataclasses.replace(cfg.reward, slo_weight=slo_weight))


def find_agent_runs(agent_dirs: list[str], cfg: EnvConfig) -> list[dict]:
    """Every training run in these directories, read from the config file each training script writes

    Refuses a run of unknown kind or one trained with other simulator settings than cfg (apart from deliberate variants)
    """
    runs = []
    for directory in agent_dirs:
        for config_file in sorted(Path(directory).glob("*_config.json")):
            run = json.loads(config_file.read_text())
            stem = str(config_file).removesuffix("_config.json")
            kind = Path(stem).name.split("_")[0]
            if kind not in AGENT_KINDS:
                raise SystemExit(f"{config_file.name}: unknown agent kind {kind!r}")
            mismatched = mismatched_settings(run["env"], cfg)
            if mismatched:
                raise SystemExit(f"{config_file.name} was trained with different {', '.join(mismatched)}; retrain it")
            if kind == "ppo" and Path(f"{stem}_best.zip").exists():
                stem += "_best"
            runs.append({"kind": kind, "stem": stem, "seed": run["args"]["seed"],
                         "slo_weight": run["env"]["reward"]["slo_weight"], "qlearning": run.get("qlearning")})
    return runs


def run_agent(trace, cfg: EnvConfig, run: dict, start_s: float) -> dict:
    """One episode from start_s with a trained agent acting greedily on the observation"""
    env = AutoscalerEnv(trace, cfg)
    if run["kind"] == "ppo":
        torch.set_num_threads(1)  # each worker runs a tiny network; extra threads only fight over cores
        agent = PPOAgent.load(run["stem"], env)
    else:
        agent = QLearningAgent(cfg.sim, QLearningConfig(**run["qlearning"]))
        agent.load(run["stem"])
    obs, _ = env.reset(options={"start_s": start_s})
    total_reward = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total_reward += reward
        if terminated or truncated:
            return {"start_s": start_s, "return": total_reward, **info["episode_metrics"]}


def run_job(trace, cfg: EnvConfig, kind: str, spec, start_s: float) -> dict:
    """Build the policy inside the worker (HPA policies hold lambdas, which do not pickle) and run one episode"""
    if kind == "reference":
        policy = next(p for p in reference_policies(cfg) + hpa_curve_policies(cfg) if p.name == spec)
        return run_reference(trace, cfg, policy, start_s)
    if kind == "oracle":
        name, plan = spec
        return run_reference(trace, cfg, OraclePolicy(plan, cold_start_intervals(cfg.sim), name), start_s)
    return run_agent(trace, cfg, spec, start_s)


def oracle_jobs(trace_name: str, cfg: EnvConfig, days: list[int], starts: list[int], slo_weights: set[float]) -> list:
    try:
        cache = load_cache(trace_name, cfg.sim.service.time_scale)
    except RuntimeError as err:
        print(f"skipping the oracle: {err}")
        return []
    cached_days = list(cache["days"])
    if cache["violations"].shape[1] < cfg.sim.max_replicas or not set(days) <= set(cached_days):
        print("skipping the oracle: the fixed-fleet cache does not cover these days or max_replicas")
        return []
    jobs = []
    for day in days:
        violations = cache["violations"][cached_days.index(day), :cfg.sim.max_replicas, :].T
        for weight in sorted(slo_weights):
            weighted = with_slo_weight(cfg, weight)
            for name, max_step in ORACLES.items():
                plan = plan_warm_replicas(violations, cfg.sim.initial_replicas, cold_start_intervals(cfg.sim),
                                          weighted.reward, max_step=max_step)
                label = {"policy": f"{name}_lam{weight:g}", "family": name, "slo_weight": weight,
                         "seed": np.nan, "day": day}
                jobs.append((label, (weighted, "oracle", (name, plan), starts[day])))
    return jobs


def is_validation_run(trace_name: str, days: list[int]) -> bool:
    """Whether these days include the code trace's validation day, whose results only choose and are not results"""
    return trace_name == "code" and VALIDATION_DAY in days


def default_days(trace_name: str, trace: Trace) -> list[int]:
    """The code trace's test days; for any other trace (the transfer test), every weekday it covers"""
    if trace_name == "code":
        return list(TEST_DAYS)
    return [day for day, start in enumerate(trace.day_starts()) if not trace.is_weekend(start)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--days", type=int, nargs="+", help="0-based days (default: see Notes)")
    parser.add_argument("--agent-dirs", nargs="+", default=[str(REPO / "results" / "qlearning"),
                                                            str(REPO / "results" / "ppo")])
    parser.add_argument("--cold-start", type=int, default=None)
    parser.add_argument("--time-scale", type=float, default=1.0, help="multiply all service times (robustness: 0.75 / 1.25)")
    parser.add_argument("--no-oracle", action="store_true")
    parser.add_argument("--out", default=str(REPO / "results" / "eval.csv"))
    args = parser.parse_args()

    cfg = EnvConfig()
    if args.cold_start is not None:
        cfg.sim.cold_start_s = args.cold_start
    cfg.sim.service.time_scale = args.time_scale
    trace_name = Path(args.trace).stem
    trace = load_trace_compact(args.trace)
    args.days = args.days or default_days(trace_name, trace)
    if min(args.days) < 0 or max(args.days) >= len(trace.day_starts()):
        raise SystemExit(f"{trace_name} covers days 0-{len(trace.day_starts()) - 1}")
    starts = [day * DAY_S for day in range(max(args.days) + 1)]

    stale = stale_calibration_sections(cfg)
    if stale:
        raise SystemExit(f"calibration sections {', '.join(stale)} are out of date; rerun the calibration scripts")
    runs = find_agent_runs(args.agent_dirs, cfg)
    print(f"{len(runs)} agent runs found in {', '.join(args.agent_dirs)}")
    jobs = [({"policy": name, "family": name, "slo_weight": np.nan, "seed": np.nan, "day": day},
             (cfg, "reference", name, starts[day]))
            for day in args.days for name in [p.name for p in reference_policies(cfg)]]
    jobs += [({"policy": policy.name, "family": HPA_CURVE, "hpa_target": policy.target, "slo_weight": np.nan,
               "seed": np.nan, "day": day}, (cfg, "reference", policy.name, starts[day]))
             for day in args.days for policy in hpa_curve_policies(cfg)]
    jobs += [({"policy": f"{run['kind']}_lam{run['slo_weight']:g}", "family": run["kind"],
               "slo_weight": run["slo_weight"], "seed": run["seed"], "day": day, "run": Path(run["stem"]).name},
              (with_slo_weight(cfg, run["slo_weight"]), run["kind"], run, starts[day]))
             for day in args.days for run in runs]
    if not args.no_oracle:
        weights = set(calibrated("reward", "slo_weights", [])) | {run["slo_weight"] for run in runs}
        jobs += oracle_jobs(trace_name, cfg, args.days, starts, weights)

    print(f"running {len(jobs)} episodes")
    results = run_in_parallel(run_job, [job for _, job in jobs], args.trace)
    labels = {"trace": trace_name, "cold_start_s": cfg.sim.cold_start_s, "time_scale": args.time_scale}
    # the label names the policy, grouping seeds and SLO weights
    df = pd.DataFrame([{**result, **label, **labels} for (label, _), result in zip(jobs, results)])

    pd.set_option("display.width", 200)
    print(df.groupby("policy")[METRICS].mean().round(4).to_string())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nper-episode results -> {out}")
    if not is_validation_run(trace_name, args.days):
        write_main_table(df, cfg, runs, out)


def write_main_table(df: pd.DataFrame, cfg: EnvConfig, runs: list[dict], out: Path):
    """Each policy at its headline SLO weight, seed as the unit, plus the per-day breakdown, if headline weights exist"""
    headline = calibration.load().get("headline")
    if headline is None:
        print("no headline SLO weights yet (scripts/choose_headline.py), so no main table")
        return
    if not calibration.matches("headline", calibration_stamp(cfg.sim)):
        raise SystemExit("the headline section is out of date; rerun the validation evaluation and choose_headline.py")
    chosen_from = set(headline["runs"])
    found = {Path(run["stem"]).name: run for run in runs}
    missing = chosen_from - set(found)
    if missing:
        print(f"warning: the headline weights were chosen with runs that are gone: {', '.join(sorted(missing))}")
    # extra seeds at a headline weight are expected (they are trained after the choice); anything else is not
    unexpected = [name for name, run in found.items() if name not in chosen_from
                  and headline["slo_weights"].get(run["kind"]) != run["slo_weight"]]
    if unexpected:
        print(f"warning: runs added since the headline weights were chosen: {', '.join(sorted(unexpected))}")
    rows = headline_rows(df, headline["slo_weights"])
    summary = summarize(rows)
    shown = METRICS + [f"{metric}_ci95" for metric in ("slo_violation_rate", "replica_minutes")] + ["seeds"]
    print(summary[shown].round(4).to_string())
    summary.to_csv(out.with_name(f"{out.stem}_summary.csv"))
    per_day(rows).to_csv(out.with_name(f"{out.stem}_per_day.csv"))
    print(f"main table -> {out.stem}_summary.csv, per-day breakdown -> {out.stem}_per_day.csv")


if __name__ == "__main__":
    main()
