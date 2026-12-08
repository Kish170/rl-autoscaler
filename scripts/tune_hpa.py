"""Tune the HPA: grid search over its metric, target and scale-down window

    * Metrics: in-flight requests per replica, and prefill busy fraction (the default HPA's metric)
    * Every setting runs on the training days and the validation day of the code trace
    * Settings that meet the SLO on every training day are shortlisted; the cheapest on the validation day wins
    * The default HPA's own setting (prefill busy, 0.8, 300 s) is in the grid, so the tuned HPA costs no more than it
      whenever the default meets the SLO

Usage:
    * python scripts/tune_hpa.py

Notes:
    * Writes the "hpa" section of autoscaler/calibration.json, read by every script that builds the tuned HPA
    * Per-day results go to results/hpa_grid.csv
    * Churn is reported, not used to choose: every added replica is paid for during its cold start,
      so flapping already costs replica-minutes
"""
from pathlib import Path
import time
import pandas as pd
from autoscaler import calibration
from autoscaler.config import SLO_MAX_VIOLATION_RATE, TRAIN_DAYS, VALIDATION_DAY, EnvConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.fixed_fleet import calibration_stamp, run_in_parallel, trace_path
from autoscaler.policies import HPAPolicy
from autoscaler.trace import DAY_S, Trace
from autoscaler.tuning import SETTING_COLUMNS, pick_hpa_settings

REPO = Path(__file__).resolve().parents[1]
TARGETS = {"in_flight": (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0), "prefill_busy": (0.6, 0.7, 0.8, 0.9, 0.95)}
WINDOWS_S = (150, 300, 600, 900, 1200)
DEFAULT_HPA = ("prefill_busy", 0.8, 300)
REPORTED = ["slo_violation_rate", "worst_hour_violation_rate", "replica_minutes", "churn"]


def one_hpa_day(trace: Trace, day: int, metric: str, target: float, stabilization_s: int) -> dict:
    """One day of the code trace under an HPA with these settings"""
    cfg = EnvConfig()
    env = AutoscalerEnv(trace, cfg)
    env.reset(options={"start_s": day * DAY_S})
    hpa = HPAPolicy(metric, target, stabilization_s=stabilization_s, decision_interval_s=cfg.sim.decision_interval_s)
    while True:
        *_, truncated, info = env.apply_delta(hpa.act(env.sim))
        if truncated:
            break
    metrics = info["episode_metrics"]
    return {"metric": metric, "target": target, "stabilization_s": stabilization_s, "day": day,
            **{key: metrics[key] for key in REPORTED}}


def main():
    days = [*TRAIN_DAYS, VALIDATION_DAY]
    jobs = [(day, metric, target, window_s) for metric, targets in TARGETS.items() for target in targets
            for window_s in WINDOWS_S for day in days]
    started = time.time()
    runs = pd.DataFrame(run_in_parallel(one_hpa_day, jobs, trace_path("code")))
    print(f"{len(jobs)} HPA days simulated in {time.time() - started:.0f} s")
    out = REPO / "results" / "hpa_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out, index=False)

    train = runs[runs.day.isin(TRAIN_DAYS)].groupby(SETTING_COLUMNS)
    validation = runs[runs.day == VALIDATION_DAY].set_index(SETTING_COLUMNS)
    table = pd.DataFrame({
        "train_worst_viol_%": 100 * train.slo_violation_rate.max(),
        "train_replica_min": train.replica_minutes.mean(),
        "train_churn": train.churn.mean(),
        "val_viol_%": 100 * validation.slo_violation_rate,
        "val_replica_min": validation.replica_minutes,
    })
    pd.set_option("display.width", 200)
    print(table.round(2).to_string())

    default = table.loc[DEFAULT_HPA]
    print(f"hpa_default {DEFAULT_HPA}: worst training-day violations {default['train_worst_viol_%']:.2f} %, "
          f"validation {default['val_viol_%']:.2f} % at {default['val_replica_min']:.0f} replica-minutes")

    chosen, meets_validation = pick_hpa_settings(runs, TRAIN_DAYS, VALIDATION_DAY, SLO_MAX_VIOLATION_RATE)
    if chosen is None:
        raise SystemExit("no settings meet the SLO on every training day; widen TARGETS or WINDOWS_S")
    metric, target, stabilization_s = chosen
    print(f"chosen: {metric}, target {target:g}, scale-down window {stabilization_s} s, "
          f"{table.loc[chosen, 'val_replica_min']:.0f} replica-minutes on the validation day"
          + ("" if meets_validation else " (no shortlisted settings meet the SLO on the validation day; fewest violations)"))
    targets = TARGETS[metric]
    if target in (targets[0], targets[-1]) or stabilization_s in (WINDOWS_S[0], WINDOWS_S[-1]):
        print("warning: the choice is at the edge of the grid; the best settings may lie outside it")

    calibration.update("hpa", {
        "metric": metric, "target": float(target), "stabilization_s": int(stabilization_s),
        "meets_slo_on_validation_day": bool(meets_validation),
        "targets_searched": {name: list(values) for name, values in TARGETS.items()},
        "windows_searched_s": list(WINDOWS_S),
        "train_days": list(TRAIN_DAYS), "validation_day": VALIDATION_DAY,
        "stamp": calibration_stamp(EnvConfig().sim),
    })
    print(f"wrote hpa section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
