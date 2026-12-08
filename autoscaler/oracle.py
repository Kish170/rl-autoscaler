"""Perfect-foresight oracle: the best warm-replica count for every decision interval of a day

    * Knows the day's traffic in advance through the fixed-fleet cache: SLO violations per interval at every fleet size
    * Minimizes the agents' own reward (replica cost, SLO penalty, churn) by dynamic programming over warm counts
    * Adds replicas a cold start ahead of when they are needed, and pays for them while they warm up
    * Can be limited to one replica per decision, like the RL agents

Notes:
    * The plan is replayed through the simulator, and the replay gives the reported numbers
"""
import numpy as np
from .config import RewardConfig


def plan_warm_replicas(violations: np.ndarray, initial_replicas: int, warmup_intervals: int, reward: RewardConfig,
                       max_step: int | None = None) -> np.ndarray:
    """Warm replica count for every interval that minimizes the day's total cost under the agents' reward weights

    violations[t, n - 1] is the SLO violations in interval t with n replicas. returns one count per interval.
    """
    n_intervals, n_sizes = violations.shape
    if not 1 <= initial_replicas <= n_sizes:
        raise ValueError(f"initial_replicas={initial_replicas} is outside the table's fleet sizes 1..{n_sizes}")
    if not isinstance(warmup_intervals, (int, np.integer)):
        raise TypeError(f"warmup_intervals must be a whole number of intervals, got {warmup_intervals!r}")
    sizes = np.arange(1, n_sizes + 1)
    change = sizes[None, :] - sizes[:, None]  # [from size, to size]
    transition_cost = reward.churn_weight * np.abs(change) + reward.replica_cost * warmup_intervals * np.maximum(change, 0)
    if max_step is not None:
        transition_cost = np.where(np.abs(change) <= max_step, transition_cost, np.inf)
    # nothing can be added before the day starts, so warm counts cannot rise during the first cold start
    no_rise_cost = np.where(change <= 0, transition_cost, np.inf)

    best_cost = np.where(sizes == initial_replicas, 0.0, np.inf)
    best_previous = np.zeros((n_intervals, n_sizes), dtype=np.int64)
    for t in range(n_intervals):
        allowed = no_rise_cost if t < warmup_intervals else transition_cost
        total = best_cost[:, None] + allowed
        best_previous[t] = total.argmin(axis=0)
        best_cost = (total[best_previous[t], np.arange(n_sizes)]
                     + reward.replica_cost * sizes + reward.slo_weight * violations[t])

    path = np.empty(n_intervals, dtype=np.int64)
    path[-1] = best_cost.argmin()
    for t in range(n_intervals - 1, 0, -1):
        path[t - 1] = best_previous[t, path[t]]
    return sizes[path]
