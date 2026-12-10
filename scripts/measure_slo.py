"""Measure TTFT with ample replicas on the training days and set the SLO threshold from it

    * With far more replicas than the traffic needs, no request waits, so each TTFT is that request's own prefill time
    * The SLO threshold is a multiple of the 95th percentile of those TTFTs, leaving the rest of the budget for queueing

Usage:
    * python scripts/measure_slo.py

Notes:
    * Uses the code trace's training days only (config.TRAIN_DAYS)
    * The multiplier is part of the problem definition (the longest prompts get as much time to queue as to prefill), so it is fixed here rather than chosen by results
    * Stops if any request waited longer than 1 ms, since the threshold would then include queueing
    * Writes the threshold to the "slo" section of autoscaler/calibration.json, which config.py reads as SimConfig.slo_ttft_s
"""
from pathlib import Path
import numpy as np
from autoscaler import calibration
from autoscaler.config import TRAIN_DAYS, SimConfig
from autoscaler.simulator import EndpointSimulator
from autoscaler.trace import DAY_S, load_trace

TRACE = Path(__file__).resolve().parents[1] / "data" / "processed" / "code.parquet"
AMPLE_REPLICAS = 48
SLO_MULTIPLIER = 2.0
MAX_WAIT_S = 0.001


def ample_replica_ttfts(trace, day: int, replicas: int) -> tuple[np.ndarray, float]:
    """TTFT of every request on one day with a fixed fleet that never scales, and the longest any request waited"""
    sim = EndpointSimulator(SimConfig(initial_replicas=replicas, max_replicas=replicas), trace, day * DAY_S, DAY_S)
    while not sim.done:
        sim.run_interval()
    started = ~np.isnan(sim.ttft)
    longest_wait_s = float(np.max(sim.ttft[started] - sim.prefill[started]))
    return sim.ttft[started], longest_wait_s


def main():
    trace = load_trace(str(TRACE))
    per_day = []
    for day in TRAIN_DAYS:
        ttft, longest_wait_s = ample_replica_ttfts(trace, day, AMPLE_REPLICAS)
        per_day.append(ttft)
        print(f"day {day}: {len(ttft):,} requests, p50 {np.median(ttft):.3f} s, p95 {np.percentile(ttft, 95):.3f} s, "
              f"max {ttft.max():.3f} s, longest wait {1000 * longest_wait_s:.2f} ms")
        if longest_wait_s > MAX_WAIT_S:
            raise SystemExit(f"requests waited up to {longest_wait_s:.3f} s on day {day}; raise AMPLE_REPLICAS")

    pooled = np.concatenate(per_day)
    p95 = float(np.percentile(pooled, 95))
    threshold = round(SLO_MULTIPLIER * p95, 2)
    unavoidable_violation_share = float(np.mean(pooled > threshold))
    print(f"training days pooled: p95 {p95:.3f} s -> SLO threshold {threshold:.2f} s "
          f"({unavoidable_violation_share:.2%} of requests exceed it even with {AMPLE_REPLICAS} replicas)")

    calibration.update("slo", {
        "slo_ttft_s": threshold, "multiplier": SLO_MULTIPLIER, "p95_ttft_ample_s": round(p95, 4),
        "replicas": AMPLE_REPLICAS, "days": list(TRAIN_DAYS), "unavoidable_violation_share": round(unavoidable_violation_share, 5),
    })
    print(f"wrote the slo section of {calibration.PATH.name}")


if __name__ == "__main__":
    main()
