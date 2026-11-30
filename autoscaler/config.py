"""Configuration for the service model, simulator, reward and environment

All tunable settings live here as dataclasses, grouped by the part of the system they control:
    * ServiceConfig: request timing for one replica (prefill and decode-step formulas fitted to Vidur)
    * SimConfig: endpoint simulation (decision interval, cold start, replica limits, batch capacity, SLO)
    * RewardConfig: weights of the reward terms (replica cost, SLO penalty, churn penalty)
    * EnvConfig: episode length, with SimConfig and RewardConfig nested inside

Notes:
    * All modules read settings through EnvConfig
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ServiceConfig:
    """Request timing for one replica (Llama-3-8B on one A100, no tensor parallelism)

    prefill_s(ctx) = p0 + p1 * ctx + p2 * ctx^2
    decode_step_s(B, K_sum) = d0 + d1 * B + d2 * K_sum
        B = requests decoding together on the replica
        K_sum = total context tokens across those requests (= B * average context)
        One decode step produces one token for every request in the batch.

    Coefficients are least-squares fits to Vidur's A100 profiling data
    time_scale multiplies every time (x0.75 / x1.25 for the robustness check).
    """
    prefill_c0_s: float = 5.31e-3
    prefill_c1_s: float = 8.40e-5
    prefill_c2_s: float = 2.26e-9
    decode_c0_s: float = 1.064e-2
    decode_c1_s: float = 2.796e-5
    decode_c2_s: float = 8.087e-8
    time_scale: float = 1.0

    def prefill_s(self, ctx):
        ctx = np.asarray(ctx, dtype=np.float64)
        return self.time_scale * (self.prefill_c0_s + self.prefill_c1_s * ctx + self.prefill_c2_s * ctx * ctx)

    def decode_step_s(self, batch: int, ctx_sum: float) -> float:
        return self.time_scale * (self.decode_c0_s + self.decode_c1_s * batch + self.decode_c2_s * ctx_sum)


@dataclass
class SimConfig:
    decision_interval_s: int = 30
    cold_start_s: int = 120
    min_replicas: int = 1
    max_replicas: int = 16
    initial_replicas: int = 4
    batch_cap: int = 32
    slo_ttft_s: float = 2.0
    service: ServiceConfig = field(default_factory=ServiceConfig)


@dataclass
class RewardConfig:
    """Reward = -(replica cost + SLO penalty + churn penalty), per decision interval.

    Sweeping slo_weight produces the cost-vs-SLO trade-off curves.
    """
    replica_cost: float = 1.0
    slo_weight: float = 0.05
    churn_weight: float = 0.5


@dataclass
class EnvConfig:
    episode_s: int = 24 * 3600
    sim: SimConfig = field(default_factory=SimConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
