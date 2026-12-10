"""Choose the headline SLO weight of each RL agent and oracle on the validation day

    * Each agent is trained, and the oracle planned, at every calibrated SLO weight; the main results table shows
      one weight per policy
    * That weight is the cheapest whose policy meets the SLO on the validation day, averaged over training seeds,
      chosen separately for each policy so none is held to another's operating point
    * The other weights stay in the trade-off curves

Usage:
    * python scripts/evaluate.py data/processed/code.parquet --days 4 --out results/eval_validation.csv
    * python scripts/choose_headline.py

Notes:
    * Reads results/eval_validation.csv, written by the first command, and refuses one that covers any other day
      or setup
    * Writes the "headline" section of autoscaler/calibration.json, which the test-day results read, with the runs
      it was chosen from, so the test-day run can warn about removed or unexpected runs (a run retrained under the
      same name is not caught)
"""
from pathlib import Path
import pandas as pd
from autoscaler import calibration
from autoscaler.config import SLO_MAX_VIOLATION_RATE, VALIDATION_DAY, EnvConfig
from autoscaler.fixed_fleet import calibration_stamp
from autoscaler.tuning import pick_headline_weights

REPO = Path(__file__).resolve().parents[1]
VALIDATION_RESULTS = REPO / "results" / "eval_validation.csv"
REQUIRED_COLUMNS = {"family", "slo_weight", "day", "trace", "cold_start_s", "time_scale", "slo_violation_rate",
                    "replica_minutes"}


def main():
    if not VALIDATION_RESULTS.exists():
        raise SystemExit(f"no {VALIDATION_RESULTS.name}; run the evaluate.py command in this script's Usage first")
    rows = pd.read_csv(VALIDATION_RESULTS)
    missing = REQUIRED_COLUMNS - set(rows.columns)
    if missing:
        raise SystemExit(f"{VALIDATION_RESULTS.name} has no {', '.join(sorted(missing))}; rerun evaluate.py")
    cfg = EnvConfig()
    if (set(rows.day) != {VALIDATION_DAY} or set(rows.trace) != {"code"}
            or set(rows.cold_start_s) != {cfg.sim.cold_start_s} or set(rows.time_scale) != {1.0}):
        raise SystemExit(f"{VALIDATION_RESULTS.name} must cover only validation day {VALIDATION_DAY} of the code trace "
                         "at the default cold start and service time")
    weighted = rows.dropna(subset=["slo_weight"])
    if weighted.empty:
        raise SystemExit("no agent or oracle rows to choose from")
    for family in ("oracle", "oracle_pm1", "qlearning", "ppo"):
        if family not in set(weighted.family):
            print(f"warning: no {family} rows, so it gets no headline weight")

    by_weight = weighted.groupby(["family", "slo_weight"]).agg(
        viol_pct=("slo_violation_rate", lambda rate: 100 * rate.mean()), replica_min=("replica_minutes", "mean"),
        seeds=("slo_violation_rate", "size"))
    pd.set_option("display.width", 200)
    print(by_weight.round(2).to_string())

    picks = pick_headline_weights(weighted, SLO_MAX_VIOLATION_RATE)
    for family, (weight, meets_slo) in picks.items():
        print(f"{family}: headline SLO weight {weight:g}"
              + ("" if meets_slo else f" (no weight meets {SLO_MAX_VIOLATION_RATE:.0%}; fewest violations)"))

    calibration.update("headline", {
        "slo_weights": {family: weight for family, (weight, _) in picks.items()},
        "meets_slo_on_validation_day": {family: meets for family, (_, meets) in picks.items()},
        "runs": sorted(weighted.run.dropna().unique().tolist()) if "run" in weighted else [],
        "validation_day": VALIDATION_DAY, "stamp": calibration_stamp(cfg.sim),
    })
    print(f"wrote headline section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
