"""Tune the HPA that reads in-flight requests: grid search over its target and scale-down window

    * Every setting runs on the training days and the validation day of the code trace
    * Settings that meet the SLO on every training day are shortlisted. The cheapest on the validation day wins
    * The default HPA (prefill busy fraction, target 0.8, 300 s) runs alongside for reference

Usage:
    * python scripts/tune_hpa.py

Notes:
    * Writes the "hpa" section of autoscaler/calibration.json, read by every script that builds the tuned HPA
    * Per-day results go to results/hpa_grid.csv
    * Churn is reported, not used to choose: every added replica is paid for during its cold start, so flapping already costs replica-minutes
"""
from pathlib import Path
import time
import pandas as pd
from autoscaler import calibration
from autoscaler.config import SLO_MAX_VIOLATION_RATE, TRAIN_DAYS, VALIDATION_DAY, EnvConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.fixed_fleet import run_in_parallel, trace_path
from autoscaler.policies import HPAPolicy
from autoscaler.trace import DAY_S, Trace
from autoscaler.tuning import SETTING_COLUMNS, pick_hpa_settings

REPO = Path(__file__).resolve().parents[1]
TARGETS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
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
    jobs = [(day, "in_flight", target, window_s) for target in TARGETS for window_s in WINDOWS_S for day in days]
    jobs += [(day, *DEFAULT_HPA) for day in days]
    started = time.time()
    runs = pd.DataFrame(run_in_parallel(one_hpa_day, jobs, trace_path("code")))
    print(f"{len(jobs)} HPA days simulated in {time.time() - started:.0f} s")
    out = REPO / "results" / "hpa_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out, index=False)

    tuned_runs = runs[runs.metric == "in_flight"]
    train = tuned_runs[tuned_runs.day.isin(TRAIN_DAYS)].groupby(SETTING_COLUMNS)
    validation = tuned_runs[tuned_runs.day == VALIDATION_DAY].set_index(SETTING_COLUMNS)
    table = pd.DataFrame({
        "train_worst_viol_%": 100 * train.slo_violation_rate.max(),
        "train_replica_min": train.replica_minutes.mean(),
        "train_churn": train.churn.mean(),
        "val_viol_%": 100 * validation.slo_violation_rate,
        "val_replica_min": validation.replica_minutes,
    })
    pd.set_option("display.width", 200)
    print(table.round(2).to_string())

    default = runs[runs.metric == DEFAULT_HPA[0]].set_index("day")
    print(f"hpa_default: worst training-day violations {100 * default.loc[list(TRAIN_DAYS), 'slo_violation_rate'].max():.2f} %, "
          f"validation {100 * default.loc[VALIDATION_DAY, 'slo_violation_rate']:.2f} % at "
          f"{default.loc[VALIDATION_DAY, 'replica_minutes']:.0f} replica-minutes")

    chosen, meets_validation = pick_hpa_settings(tuned_runs, TRAIN_DAYS, VALIDATION_DAY, SLO_MAX_VIOLATION_RATE)
    if chosen is None:
        raise SystemExit("no settings meet the SLO on every training day; widen TARGETS or WINDOWS_S")
    target, stabilization_s = chosen
    print(f"chosen: target {target:g} in-flight per replica, scale-down window {stabilization_s} s"
          + ("" if meets_validation else " (no shortlisted settings meet the SLO on the validation day; fewest violations)"))
    if target in (TARGETS[0], TARGETS[-1]) or stabilization_s in (WINDOWS_S[0], WINDOWS_S[-1]):
        print("warning: the choice is at the edge of the grid; the best settings may lie outside it")

    calibration.update("hpa", {
        "in_flight_target": float(target), "stabilization_s": int(stabilization_s),
        "meets_slo_on_validation_day": bool(meets_validation),
        "targets_searched": list(TARGETS), "windows_searched_s": list(WINDOWS_S),
        "train_days": list(TRAIN_DAYS), "validation_day": VALIDATION_DAY,
    })
    print(f"wrote hpa section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
