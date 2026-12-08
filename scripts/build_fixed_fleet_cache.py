"""Simulate every day at every fixed fleet size from 1 to 40, for each trace and service time scale we evaluate

    * Answers "what happens on day d with n replicas that never scale?" for every day and fleet size
    * Read later by the static sizing (training days), the oracle (per-interval violations), the evaluation
      (static baselines on test days), the transfer test (conv) and the robustness check (time scales 0.75 / 1.25)

Usage:
    * python scripts/build_fixed_fleet_cache.py

Notes:
    * Output: results/cache/fixed_fleet_<trace>_ts<time scale>.npz, arrays indexed [day, fleet size - 1, ...]
    * A variant is skipped if its file was built from the current simulator code, SLO threshold and trace file
    * About 7 minutes per variant on 6 cores
"""
import dataclasses
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from autoscaler.config import SLO_MAX_VIOLATION_RATE, SimConfig
from autoscaler.fixed_fleet import cache_path, is_current, run_in_parallel, simulate_fixed_fleet
from autoscaler.trace import Trace, load_trace_compact

REPO = Path(__file__).resolve().parents[1]
VARIANTS = (("code", 1.0), ("conv", 1.0), ("code", 0.75), ("code", 1.25))  # (trace, service time scale)
MAX_FLEET = 40
METRICS = ("slo_violation_rate", "worst_hour_violation_rate", "p95_ttft_s", "p95_e2e_s", "p95_tpot_s",
           "unserved_overdue", "out_of_fit_range")


def one_fleet_day(trace: Trace, day: int, replicas: int, time_scale: float) -> dict:
    """One day at a fixed fleet size and the given service time scale"""
    cfg = SimConfig()
    cfg = dataclasses.replace(cfg, service=dataclasses.replace(cfg.service, time_scale=time_scale))
    violations, summary = simulate_fixed_fleet(trace, cfg, day, replicas)
    return {"violations": violations, "requests": summary["requests"], **{m: summary[m] for m in METRICS}}


def simulator_version() -> str:
    """The last commit that changed the simulator or this script, with -dirty if either has uncommitted changes"""
    paths = ("autoscaler", "scripts/build_fixed_fleet_cache.py")

    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    return git("log", "-1", "--format=%h", "--", *paths) + ("-dirty" if git("status", "--porcelain", "--", *paths) else "")


def trace_path(trace_name: str) -> str:
    return str(REPO / "data" / "processed" / f"{trace_name}.parquet")


def build(trace_name: str, time_scale: float, stamp: dict) -> None:
    """Simulate every day of one trace at every fleet size and save the results with their stamp"""
    days = list(range(len(load_trace_compact(trace_path(trace_name)).day_starts())))
    fleet_sizes = list(range(1, MAX_FLEET + 1))
    jobs = [(day, n, time_scale) for day in days for n in fleet_sizes]
    started = time.time()
    results = run_in_parallel(one_fleet_day, jobs, trace_path(trace_name))
    print(f"{trace_name} ts{time_scale:g}: {len(jobs)} fixed-fleet days simulated in {time.time() - started:.0f} s")

    def grid(key: str) -> np.ndarray:
        return np.array([r[key] for r in results]).reshape(len(days), len(fleet_sizes), *np.shape(results[0][key]))

    out_of_range = int(grid("out_of_fit_range").sum())
    if out_of_range:
        print(f"  warning: {out_of_range} timing-formula uses outside the fitted range")
    short_days = [d for d, rate in zip(days, grid("slo_violation_rate")[:, -1]) if rate > SLO_MAX_VIOLATION_RATE]
    if short_days:
        print(f"  warning: even {MAX_FLEET} replicas miss the SLO on days {short_days}; raise MAX_FLEET")
    out = cache_path(trace_name, time_scale)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, days=np.array(days), fleet_sizes=np.array(fleet_sizes), violations=grid("violations"),
                        requests=grid("requests")[:, 0], **{m: grid(m) for m in METRICS},
                        time_scale=time_scale, **stamp)
    print(f"  wrote {out.relative_to(REPO)}")


def main():
    version, slo_ttft_s = simulator_version(), SimConfig().slo_ttft_s
    print(f"simulator {version}, SLO {slo_ttft_s} s")
    for trace_name, time_scale in VARIANTS:
        stamp = {"simulator_version": version, "slo_ttft_s": slo_ttft_s,
                 "trace_mtime_s": os.path.getmtime(trace_path(trace_name))}
        if is_current(cache_path(trace_name, time_scale), stamp):
            print(f"{trace_name} ts{time_scale:g}: already current, skipped")
        else:
            build(trace_name, time_scale, stamp)


if __name__ == "__main__":
    main()
