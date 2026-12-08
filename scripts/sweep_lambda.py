"""Sweep the SLO weight (lambda) through the oracle on the training days and choose the weights for RL training

    * For each weight and training day: plan with perfect foresight, then replay the plan through the simulator
    * Both oracles: free jumps, and one replica per decision like the RL agents
    * The chosen weights span from where the oracle is mostly late on an average training day to where it is
      almost never late on its worst one, so the RL agents and the trade-off curves cover the whole useful range

Usage:
    * python scripts/sweep_lambda.py

Notes:
    * Reads the code fixed-fleet cache at service time scale 1.0 (refuses a stale one)
    * Writes the "reward" section of autoscaler/calibration.json and per-day results to results/lambda_sweep.csv
    * Prints the planner-vs-replay gap and checks the oracle against static_peak
"""
import dataclasses
from pathlib import Path
import time
import numpy as np
import pandas as pd
from autoscaler import calibration
from autoscaler.config import SLO_MAX_VIOLATION_RATE, TRAIN_DAYS, EnvConfig, calibrated
from autoscaler.env import AutoscalerEnv
from autoscaler.fixed_fleet import calibration_stamp, load_cache, run_in_parallel, trace_path
from autoscaler.oracle import OraclePolicy, cold_start_intervals, estimate_plan, plan_warm_replicas
from autoscaler.trace import DAY_S, Trace
from autoscaler.tuning import pick_slo_weights

REPO = Path(__file__).resolve().parents[1]
SLO_WEIGHTS = np.logspace(-3, 1, 17)
MOST_LATE = 0.5
FEWEST_LATE = 0.0001
CHOSEN_COUNT = 6
ORACLES = {"oracle": None, "oracle_pm1": 1}


def one_oracle_day(trace: Trace, day: int, slo_weight: float, oracle: str, violations: np.ndarray) -> dict:
    """Plan one training day with perfect foresight at this SLO weight, then replay the plan"""
    cfg = EnvConfig()
    cfg.reward = dataclasses.replace(cfg.reward, slo_weight=slo_weight)
    warmup = cold_start_intervals(cfg.sim)
    plan = plan_warm_replicas(violations, cfg.sim.initial_replicas, warmup, cfg.reward, max_step=ORACLES[oracle])
    estimate = estimate_plan(plan, violations, cfg.sim.initial_replicas, warmup, cfg.sim.decision_interval_s)
    replay = AutoscalerEnv(trace, cfg).run_day(OraclePolicy(plan, warmup, name=oracle), day * DAY_S)
    return {"oracle": oracle, "slo_weight": slo_weight, "day": day,
            "slo_violation_rate": replay["slo_violation_rate"], "replica_minutes": replay["replica_minutes"],
            "churn": replay["churn"], "worst_hour_violation_rate": replay["worst_hour_violation_rate"],
            "planned_violation_rate": estimate["slo_violations"] / replay["requests"],
            "planned_replica_minutes": estimate["replica_minutes"]}


def main():
    cfg = EnvConfig()
    cache = load_cache("code", 1.0)
    days = list(cache["days"])
    if cache["violations"].shape[1] < cfg.sim.max_replicas:
        raise SystemExit(f"the cache stops at {cache['violations'].shape[1]} replicas, below max_replicas; "
                         "raise MAX_FLEET in scripts/build_fixed_fleet_cache.py and rebuild the cache")
    static_peak = calibrated("sizing", "static_peak", None)
    if static_peak is None:
        raise SystemExit("run scripts/size_statics.py first")
    tables = {day: cache["violations"][days.index(day), :cfg.sim.max_replicas, :].T for day in TRAIN_DAYS}
    rises = np.mean([np.mean(np.diff(table, axis=1) > 0) for table in tables.values()])
    print(f"violations rise with one more replica in {100 * rises:.3f} % of (interval, fleet size) cells")

    jobs = [(day, float(weight), oracle, tables[day]) for oracle in ORACLES for weight in SLO_WEIGHTS for day in TRAIN_DAYS]
    started_s = time.time()
    runs = pd.DataFrame(run_in_parallel(one_oracle_day, jobs, trace_path("code")))
    print(f"{len(jobs)} oracle days planned and replayed in {time.time() - started_s:.0f} s")
    out = REPO / "results" / "lambda_sweep.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out, index=False)

    by_weight = runs.groupby(["oracle", "slo_weight"])
    table = pd.DataFrame({
        "viol_%": 100 * by_weight.slo_violation_rate.mean(),
        "worst_day_viol_%": 100 * by_weight.slo_violation_rate.max(),
        "planned_viol_%": 100 * by_weight.planned_violation_rate.mean(),
        "replica_min": by_weight.replica_minutes.mean(),
        "planned_replica_min": by_weight.planned_replica_minutes.mean(),
        "churn": by_weight.churn.mean(),
    })
    pd.set_option("display.width", 200)
    print(table.round(3).to_string())

    free = runs[runs.oracle == "oracle"].groupby("slo_weight").slo_violation_rate
    weights = pick_slo_weights(free.mean(), free.max(), MOST_LATE, FEWEST_LATE, CHOSEN_COUNT)
    print(f"chosen SLO weights: {weights}")

    safe_weight = SLO_WEIGHTS[np.abs(np.log(SLO_WEIGHTS / weights[-1])).argmin()]  # chosen weights are rounded
    if free.max()[safe_weight] > FEWEST_LATE:
        print(f"note: no weight searched gets every training day to {100 * FEWEST_LATE:g} %; the safe end is the grid edge")
    safe = runs[(runs.oracle == "oracle") & (runs.slo_weight == safe_weight)]
    static_peak_minutes = static_peak * DAY_S / 60
    meets_slo = bool((safe.slo_violation_rate <= SLO_MAX_VIOLATION_RATE).all())
    print(f"oracle at SLO weight {safe.slo_weight.iloc[0]:.3g}: meets the SLO on every training day: {meets_slo}; "
          f"{safe.replica_minutes.mean():.0f} replica-minutes a day vs static_peak {static_peak_minutes:.0f}")

    calibration.update("reward", {
        "slo_weights": weights, "most_late": MOST_LATE, "fewest_late": FEWEST_LATE,
        "weights_searched": [float(f"{weight:.3g}") for weight in SLO_WEIGHTS], "train_days": list(TRAIN_DAYS),
        "stamp": calibration_stamp(cfg.sim),
    })
    print(f"wrote reward section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
