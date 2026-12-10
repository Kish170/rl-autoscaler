"""Configuration for the service model, simulator, reward and environment

All tunable settings live here as dataclasses, grouped by the part of the system they control:
    * ServiceConfig: request timing for one replica (prefill and decode-step formulas fitted to Vidur)
    * SimConfig: endpoint simulation (decision interval, cold start, replica limits, per-replica memory budget, SLO)
    * RewardConfig: weights of the reward terms (replica cost, SLO penalty, churn penalty)
    * EnvConfig: episode length, with SimConfig and RewardConfig nested inside

Notes:
    * The environment takes an EnvConfig; the simulator and fixed-fleet runs take its SimConfig directly
    * The ServiceConfig defaults come from service_model.json, written by scripts/fit_service_model.py, so fitted numbers are never copied by hand
    * Measured settings such as the SLO threshold come from calibration.json, written by the calibration scripts
    * Day split of the code trace: anything fitted to data uses TRAIN_DAYS, anything chosen by comparing results uses VALIDATION_DAY, and TEST_DAYS are used only for the final evaluation
"""
from dataclasses import dataclass, field
import json
from pathlib import Path
import numpy as np
from . import calibration

SERVICE_MODEL = json.loads((Path(__file__).parent / "service_model.json").read_text())
CALIBRATION = calibration.load()

TRAIN_DAYS = (0, 1, 2, 3)
VALIDATION_DAY = 4
TEST_DAYS = (5, 6)
SLO_MAX_VIOLATION_RATE = 0.05


def calibrated(section: str, key: str, default):
    """A value measured by a calibration script, or `default` before that script has run"""
    return CALIBRATION.get(section, {}).get(key, default)


@dataclass
class ServiceConfig:
    """Request timing for one replica (Llama-3-8B on one A100, no tensor parallelism)

    prefill_s(ctx) = p0 + p1 * ctx + p2 * ctx^2
    decode_step_s(B, K_sum) = d0 + d1 * B + d2 * K_sum
        B = requests decoding together on the replica
        K_sum = total context tokens across those requests (= B * average context)
        One decode step produces one token for every request in the batch.

    Coefficients are least-squares fits to Vidur's A100 profiling data, valid for batches up to fit_max_batch, prompt + reply up to fit_max_context and total decode-batch context up to fit_max_kv_sum
    time_scale multiplies every time (x0.75 / x1.25 for the robustness check)
    """
    prefill_c0_s: float = SERVICE_MODEL["prefill"]["c0_s"]
    prefill_c1_s: float = SERVICE_MODEL["prefill"]["c1_s"]
    prefill_c2_s: float = SERVICE_MODEL["prefill"]["c2_s"]
    decode_c0_s: float = SERVICE_MODEL["decode"]["c0_s"]
    decode_c1_s: float = SERVICE_MODEL["decode"]["c1_s"]
    decode_c2_s: float = SERVICE_MODEL["decode"]["c2_s"]
    fit_max_batch: int = SERVICE_MODEL["fit_range"]["max_batch"]
    fit_max_context: int = SERVICE_MODEL["fit_range"]["max_context"]
    fit_max_kv_sum: int = SERVICE_MODEL["fit_range"]["max_kv_sum"]
    time_scale: float = 1.0

    def prefill_s(self, ctx):
        ctx = np.asarray(ctx, dtype=np.float64)
        return self.time_scale * (self.prefill_c0_s + self.prefill_c1_s * ctx + self.prefill_c2_s * ctx * ctx)

    def decode_step_s(self, batch: int, ctx_sum: float) -> float:
        return self.time_scale * (self.decode_c0_s + self.decode_c1_s * batch + self.decode_c2_s * ctx_sum)


@dataclass
class SimConfig:
    """Endpoint simulation settings

    How many requests one replica can run at once is limited the way a vLLM server limits it:
        * max_running_requests: a hard cap on running requests (vLLM calls this max_num_seqs)
        * kv_budget_tokens: GPU memory left for the KV cache after the model weights

    Defaults describe Llama-3-8B in fp16 on one A100-80GB (the GPU Vidur profiled), giving about 467k tokens
    """
    decision_interval_s: int = 30
    cold_start_s: int = 120
    min_replicas: int = 1
    max_replicas: int = calibrated("sizing", "max_replicas", 16)
    initial_replicas: int = calibrated("sizing", "initial_replicas", 4)
    max_running_requests: int = 256
    gpu_total_memory_gib: float = 80.0
    gpu_memory_utilization: float = 0.9
    model_params: float = 8.03e9
    bytes_per_param: int = 2
    kv_bytes_per_token: int = 2 * 32 * 8 * 128 * 2
    slo_ttft_s: float = calibrated("slo", "slo_ttft_s", 2.0)
    service: ServiceConfig = field(default_factory=ServiceConfig)

    @property
    def kv_budget_tokens(self) -> int:
        """Tokens of KV cache one replica can hold"""
        usable_bytes = self.gpu_total_memory_gib * 2**30 * self.gpu_memory_utilization
        weight_bytes = self.model_params * self.bytes_per_param
        return int((usable_bytes - weight_bytes) // self.kv_bytes_per_token)


@dataclass
class RewardConfig:
    """Reward = -(replica cost + SLO penalty + churn penalty), per decision interval

    Sweeping slo_weight produces the cost-vs-SLO trade-off curves.
    """
    replica_cost: float = 1.0
    slo_weight: float = 0.05
    churn_weight: float = 0.5


@dataclass
class EnvConfig:
    """Episode length, plus the simulator and reward settings the environment uses"""

    episode_s: int = 24 * 3600
    sim: SimConfig = field(default_factory=SimConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)


@dataclass
class QLearningConfig:
    """Tabular Q-learning settings

    Epsilon falls linearly from epsilon_start to epsilon_end over the first epsilon_decay_fraction of the episodes, then stays at epsilon_end
    """
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.6
    episodes: int = 200
    use_weekend: bool = True


@dataclass
class PPOConfig:
    """PPO settings (stable-baselines3)

    Each update collects n_steps from each of n_envs workers, so one rollout is n_steps * n_envs decisions
    """
    gamma: float = 0.99
    learning_rate: float = 3e-4
    n_steps: int = 512
    batch_size: int = 256
    n_epochs: int = 10
    n_envs: int = 8
    total_timesteps: int = 300_000
