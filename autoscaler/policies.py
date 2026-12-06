"""Reference (non-learning) scaling policies used as baselines for the RL agents

Each policy decides how many replicas to add or remove at every decision:
    * StaticPolicy: keeps a fixed number of replicas all day (the episode starts at that number)
    * HPAPolicy: the Kubernetes Horizontal Pod Autoscaler rule, desired = ceil(current * metric / target), with a tolerance band and a 300 s scale-down window

Notes:
    * Every policy exposes act(sim) -> delta with delta in {-1, 0, +1}, so it runs through the same environment as the RL agents (action = delta + 1)
    * These policies read the simulator directly, while the RL agents only see the observation vector
"""
import math
from collections import deque

from .simulator import EndpointSimulator


class StaticPolicy:
    """Fixed number of replicas. Start the episode with initial_replicas = n"""

    def __init__(self, n: int):
        self.n = n
        self.name = f"static_{n}"

    def reset(self):
        pass

    def act(self, sim: EndpointSimulator) -> int:
        diff = self.n - sim.total_replicas
        return (diff > 0) - (diff < 0)


class HPAPolicy:
    """Kubernetes Horizontal Pod Autoscaler rule: desired = ceil(current * metric / target)

        * No change while |metric / target - 1| <= tolerance
        * Scale-down uses the highest recommendation over the stabilization window (default 300 s), so a short dip doesn't remove replicas
        * metric = "utilization": share of warm capacity in use (sim.kv_occupancy); metric = "queue": waiting requests per warm replica
    """

    def __init__(self, target: float = 0.8, metric: str = "utilization", tolerance: float = 0.1,
                 stabilization_s: int = 300, decision_interval_s: int = 30):
        assert metric in ("utilization", "queue")
        self.target = target
        self.metric = metric
        self.tolerance = tolerance
        self.window = max(1, stabilization_s // decision_interval_s)
        self.name = f"hpa_{metric}_{target:g}"
        self.reset()

    def reset(self):
        self.history: deque[int] = deque(maxlen=self.window)

    def _metric(self, sim: EndpointSimulator) -> float:
        if self.metric == "utilization":
            return sim.kv_occupancy
        return sim.waiting / max(sim.total_warm, 1)

    def act(self, sim: EndpointSimulator) -> int:
        current = max(sim.total_warm, 1)
        ratio = self._metric(sim) / self.target
        desired = current if abs(ratio - 1.0) <= self.tolerance else math.ceil(current * ratio)
        desired = max(desired, sim.cfg.min_replicas)
        self.history.append(desired)
        total = sim.total_replicas
        if desired > total:
            return 1
        if max(self.history) < total:
            return -1
        return 0
