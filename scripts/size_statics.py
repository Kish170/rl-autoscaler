"""Size the static baselines and the replica budget from the training days of the code trace

    * static_avg: enough replicas for the average weekday load (prefill or KV cache, whichever needs more)
    * static_best: smallest fixed fleet that meets the SLO over the whole day, on every training day
    * static_peak: smallest fixed fleet that meets the SLO in its worst hour, on every training day
    * max_replicas: the most replicas any adaptive policy may run, static_peak plus headroom for busier days
    * initial_replicas: every adaptive policy starts the day at static_avg

Usage:
    * python scripts/size_statics.py

Notes:
    * Reads the code fixed-fleet cache at service time scale 1.0, and refuses one built from other code, SLO or trace
    * Writes the "sizing" section of autoscaler/calibration.json, which config.py reads
    * Stops if max_replicas would not cover the validation day's worst hour
"""
import math
import numpy as np
from autoscaler import calibration
from autoscaler.config import SLO_MAX_VIOLATION_RATE, TRAIN_DAYS, VALIDATION_DAY, SimConfig
from autoscaler.fixed_fleet import calibration_stamp, load_cache, trace_path
from autoscaler.sizing import average_load_replicas, smallest_fleet
from autoscaler.trace import DAY_S, load_trace_compact

BUDGET_HEADROOM = 1.25


def main():
    cfg = SimConfig()
    cache = load_cache("code", 1.0)
    days, fleet_sizes = list(cache["days"]), cache["fleet_sizes"]
    train = [days.index(d) for d in TRAIN_DAYS]
    meets_day = cache["slo_violation_rate"] <= SLO_MAX_VIOLATION_RATE
    meets_worst_hour = cache["worst_hour_violation_rate"] <= SLO_MAX_VIOLATION_RATE

    trace = load_trace_compact(trace_path("code"))
    weekdays = [d for d in TRAIN_DAYS if not trace.is_weekend(d * DAY_S)]
    prefill_demand, kv_demand = average_load_replicas(trace, cfg, weekdays)
    static_avg = math.ceil(max(prefill_demand, kv_demand))
    static_best = smallest_fleet(meets_day[train], fleet_sizes)
    static_peak = smallest_fleet(meets_worst_hour[train], fleet_sizes)
    validation_peak = smallest_fleet(meets_worst_hour[[days.index(VALIDATION_DAY)]], fleet_sizes)
    if None in (static_best, static_peak, validation_peak):
        raise SystemExit(f"no fleet up to {fleet_sizes[-1]} replicas meets the SLO; "
                         "raise MAX_FLEET and rebuild the cache")
    max_replicas = math.ceil(BUDGET_HEADROOM * static_peak)
    if max(validation_peak, static_avg) > max_replicas:
        raise SystemExit(f"max_replicas {max_replicas} is below the validation day's worst-hour fleet "
                         f"({validation_peak}) or static_avg ({static_avg}); raise BUDGET_HEADROOM")

    print(f"training weekdays {weekdays}: prefill demand {prefill_demand:.2f}, KV demand {kv_demand:.3f} replicas")
    for name, n in (("static_avg", static_avg), ("static_best", static_best), ("static_peak", static_peak)):
        column = int(np.flatnonzero(fleet_sizes == n)[0])
        rates = np.round(100 * cache["slo_violation_rate"][train, column], 2)
        worst = np.round(100 * cache["worst_hour_violation_rate"][train, column], 2)
        print(f"  {name:11s} {n:2d} replicas: violations per training day {rates} %, worst hour {worst} %")
    print(f"max_replicas {max_replicas} (validation day {VALIDATION_DAY} worst hour needs {validation_peak})")

    calibration.update("sizing", {
        "static_avg": static_avg, "static_best": static_best, "static_peak": static_peak,
        "max_replicas": max_replicas, "initial_replicas": static_avg, "budget_headroom": BUDGET_HEADROOM,
        "validation_peak_replicas": validation_peak, "prefill_demand_replicas": round(prefill_demand, 3),
        "kv_demand_replicas": round(kv_demand, 4), "weekdays_for_static_avg": weekdays, "train_days": list(TRAIN_DAYS),
        "stamp": calibration_stamp(cfg, with_fleet_limits=False),
    })
    print(f"wrote sizing section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
