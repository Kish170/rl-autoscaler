"""Episode-level evaluation metrics"""
import numpy as np
from .simulator import EndpointSimulator, IntervalStats


class EpisodeRecorder:
    """Accumulates per-interval totals; per-request metrics are read from the simulator at the end"""

    def __init__(self):
        self.replica_seconds = 0.0
        self.churn = 0
        self.replicas_trace: list = []

    def record(self, stats: IntervalStats, applied_delta: int, replicas: int) -> None:
        self.replica_seconds += stats.replica_seconds
        self.churn += abs(applied_delta)
        self.replicas_trace.append(replicas)

    def summary(self, sim: EndpointSimulator) -> dict:
        slo = sim.cfg.slo_ttft_s
        started = ~np.isnan(sim.ttft)
        violated = started & (sim.ttft > slo)
        overdue = sim.overdue_waiting()

        hour = ((sim.arrival - sim.arrival[0]) // 3600).astype(np.int64) if sim.n else np.array([], dtype=np.int64)
        per_hour_started = np.bincount(hour[started], minlength=1)
        per_hour_viol = np.bincount(hour[violated], minlength=len(per_hour_started))
        with np.errstate(invalid="ignore", divide="ignore"):
            hourly_rate = np.where(per_hour_started > 0, per_hour_viol / per_hour_started, 0.0)

        def p95(x):
            return float(np.percentile(x, 95)) if len(x) else float("nan")

        decoded = started & (sim.gen > 1)
        tpot = (sim.e2e[decoded] - sim.ttft[decoded]) / (sim.gen[decoded] - 1)
        return {
            "requests": int(sim.n),
            "slo_violation_rate": (int(violated.sum()) + overdue) / max(sim.n, 1),
            "p95_ttft_s": p95(sim.ttft[started]),
            "p95_e2e_s": p95(sim.e2e[started]),
            "p95_tpot_s": p95(tpot),
            "replica_minutes": self.replica_seconds / 60.0,
            "churn": self.churn,
            "worst_hour_violation_rate": float(hourly_rate.max()) if len(hourly_rate) else 0.0,
            "unserved_overdue": overdue,
            "out_of_fit_range": sim.out_of_fit_range,
        }
