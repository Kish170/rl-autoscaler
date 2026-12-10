"""Reference (non-learning) scaling policies used as baselines for the RL agents

Each policy decides how many replicas to add or remove at every decision:
    * StaticPolicy: keeps a fixed number of replicas all day
    * HPAPolicy: the Kubernetes Horizontal Pod Autoscaler rule with its default scaling behaviour, on a chosen load metric

Notes:
    * Every policy exposes act(sim) -> change in replicas, applied through AutoscalerEnv.apply_delta so it is scored exactly like the RL agents
    * These policies read the simulator directly, while the RL agents only see the observation vector
"""
import math
from collections import deque

from .simulator import EndpointSimulator

SCALE_UP_PERIOD_S = 15
SCALE_UP_MAX_FACTOR = 2
SCALE_UP_MAX_EXTRA_REPLICAS = 4
HPA_METRICS = {
    "prefill_busy": lambda sim: sim.prefill_busy_fraction,
    "in_flight": lambda sim: sim.in_flight_per_replica,
}


class StaticPolicy:
    """Fixed number of replicas"""

    def __init__(self, n: int):
        self.n = n
        self.name = f"static_{n}"

    def reset(self):
        pass

    def act(self, sim: EndpointSimulator) -> int:
        return self.n - sim.total_replicas


class HPAPolicy:
    """Kubernetes Horizontal Pod Autoscaler with its default scaling behaviour

        * Desired replicas = ceil(warm replicas x metric / target)
        * metric: "prefill_busy" (share of the last interval prefill lines were busy, standing in for GPU utilization)
          or "in_flight" (admitted plus queued requests per warm replica)
        * No change while the metric is within `tolerance` of the target
        * Replicas still starting count as zero load, so a scale-up already under way is not repeated
        * Scale-up is limited to max(2x, +4) replicas per 15 s (Kubernetes defaults); scale-down follows the highest recommendation
          of the last `stabilization_s`, so a short dip does not remove replicas
        * max_step=1 limits every decision to one replica, like the RL agents
    """

    def __init__(self, metric: str, target: float, tolerance: float = 0.1, stabilization_s: int = 300,
                 decision_interval_s: int = 30, max_step: int | None = None, name: str | None = None):
        self.read_metric = HPA_METRICS[metric]
        self.target = target
        self.tolerance = tolerance
        self.window = max(1, stabilization_s // decision_interval_s)
        self.limit_periods = max(1, decision_interval_s // SCALE_UP_PERIOD_S)
        self.max_step = max_step
        self.name = name or (f"hpa_{metric}_{target:g}" + ("_pm1" if max_step == 1 else ""))
        self.reset()

    def reset(self):
        self.recommendations: deque[int] = deque(maxlen=self.window)

    def recommend(self, sim: EndpointSimulator) -> int:
        """Replica count the metric asks for right now, before stabilization and rate limits"""
        total = sim.total_replicas
        metric = self.read_metric(sim)
        needed = sim.total_warm * metric / self.target
        if abs(metric / self.target - 1) <= self.tolerance:
            return total
        if metric > self.target and needed <= total * (1 + self.tolerance):
            return total  # replicas still warming up already cover the extra load
        return max(math.ceil(needed), sim.cfg.min_replicas)

    def act(self, sim: EndpointSimulator) -> int:
        total = sim.total_replicas
        if not self.recommendations:
            self.recommendations.extend([total] * (self.window - 1))
        self.recommendations.append(self.recommend(sim))
        if self.recommendations[-1] > total:
            limit = total
            for _ in range(self.limit_periods):
                limit = max(SCALE_UP_MAX_FACTOR * limit, limit + SCALE_UP_MAX_EXTRA_REPLICAS)
            desired = min(self.recommendations[-1], limit)
        else:
            desired = min(max(self.recommendations), total)
        desired = min(desired, sim.cfg.max_replicas)
        if self.max_step is not None:
            return max(-self.max_step, min(desired - total, self.max_step))
        return desired - total
