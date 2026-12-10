"""Gymnasium environment wrapping the endpoint simulator

MDP summary:
    * Step: one decision interval (default 30 s)
    * Action: Discrete(3) -> {0: remove a replica, 1: hold, 2: add a replica}
    * Observation: 11 raw (unscaled) features, indexed by the OBS_* constants below: waiting requests, prefill backlog (s), KV occupancy, warm replicas, warming replicas, request rate (/s), token rate (/s), sin and cos of time of day, weekend flag, prefill busy fraction
    * Reward: -(replica cost + SLO penalty + churn penalty) for the interval
    * Episodes: one day of trace, sampled from the training days unless told otherwise. The task is continuing, so the episode end is a time limit: `truncated=True`, `terminated` is always False

Notes:
    * Observations are not scaled here: PPO normalizes them with VecNormalize, and tabular Q-learning bins raw values (its bin edges are in seconds)
    * Rates are averaged over the last decision interval
    * Baselines that change the fleet by more than one replica call apply_delta, which scores the interval exactly like step
    * run_day replays a whole day under a reference policy
"""
import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from .config import TRAIN_DAYS, EnvConfig
from .metrics import EpisodeRecorder
from .simulator import EndpointSimulator
from .trace import DAY_S, Trace

ACTION_TO_DELTA = (-1, 0, 1)

OBS_WAITING = 0
OBS_BACKLOG = 1
OBS_KV_OCC = 2
OBS_WARM = 3
OBS_WARMING = 4
OBS_REQ_RATE = 5
OBS_TOK_RATE = 6
OBS_SIN_TOD = 7
OBS_COS_TOD = 8
OBS_WEEKEND = 9
OBS_PREFILL_BUSY = 10
N_OBS = 11


class AutoscalerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, trace: Trace, cfg: EnvConfig | None = None, day_starts: list[int] | None = None):
        """trace: per-request trace to replay
        day_starts: start times (s) an episode may begin at
            Defaults to the code trace's training days, or 0 if the trace is shorter than a day
        """
        super().__init__()
        self.trace = trace
        self.cfg = cfg or EnvConfig()
        train_starts = [start for day, start in enumerate(trace.day_starts()) if day in TRAIN_DAYS]
        self.day_starts = day_starts if day_starts is not None else (train_starts or [0])
        self.action_space = spaces.Discrete(3)

        # smallest and largest value each feature can take; counts and rates have no upper limit
        obs_min = np.zeros(N_OBS, dtype=np.float32)
        obs_max = np.full(N_OBS, np.inf, dtype=np.float32)
        obs_min[[OBS_SIN_TOD, OBS_COS_TOD]] = -1.0
        obs_max[[OBS_KV_OCC, OBS_SIN_TOD, OBS_COS_TOD, OBS_WEEKEND, OBS_PREFILL_BUSY]] = 1.0
        obs_max[[OBS_WARM, OBS_WARMING]] = self.cfg.sim.max_replicas
        self.observation_space = spaces.Box(low=obs_min, high=obs_max, dtype=np.float32)

        self.sim: EndpointSimulator | None = None
        self.recorder: EpisodeRecorder | None = None
        self._last_rates = (0.0, 0.0)

    def _obs(self) -> np.ndarray:
        sim = self.sim
        angle = 2 * math.pi * self.trace.second_of_day(sim.now_s) / DAY_S
        obs = np.zeros(N_OBS, dtype=np.float32)
        obs[OBS_WAITING] = sim.waiting
        obs[OBS_BACKLOG] = sim.prefill_backlog_s
        obs[OBS_KV_OCC] = sim.kv_occupancy
        obs[OBS_WARM] = sim.total_warm
        obs[OBS_WARMING] = len(sim.warming_replicas)
        obs[OBS_REQ_RATE], obs[OBS_TOK_RATE] = self._last_rates
        obs[OBS_SIN_TOD] = math.sin(angle)
        obs[OBS_COS_TOD] = math.cos(angle)
        obs[OBS_WEEKEND] = float(self.trace.is_weekend(sim.now_s))
        obs[OBS_PREFILL_BUSY] = sim.prefill_busy_fraction
        return obs

    def _info(self, applied: int = 0, stats=None) -> dict:
        sim = self.sim
        info = {
            "now_s": sim.now_s,
            "replicas": sim.total_replicas,
            "warm": sim.total_warm,
            "waiting": sim.waiting,
            "kv_occupancy": sim.kv_occupancy,
            "applied_delta": applied,
        }
        if stats is not None:
            info.update(arrivals=stats.arrivals, started=stats.started, slo_violations=stats.slo_violations)
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "start_s" in options:
            start = float(options["start_s"])
        else:
            start = float(self.np_random.choice(self.day_starts))
        self.sim = EndpointSimulator(self.cfg.sim, self.trace, start, self.cfg.episode_s)
        self.recorder = EpisodeRecorder()
        self._last_rates = (0.0, 0.0)
        return self._obs(), self._info()

    def step(self, action):
        return self.apply_delta(ACTION_TO_DELTA[int(action)])

    def apply_delta(self, delta: int):
        """Change the fleet by any number of replicas (within the budget), then run one decision interval like step

        Not part of the gymnasium API, so call it on the unwrapped env
        """
        applied = self.sim.scale(delta)
        stats = self.sim.run_interval()

        delta_t = self.cfg.sim.decision_interval_s
        self._last_rates = (stats.arrivals / delta_t, stats.arrival_tokens / delta_t)

        weights = self.cfg.reward
        avg_replicas = stats.replica_seconds / delta_t
        reward = -(weights.replica_cost * avg_replicas
                   + weights.slo_weight * stats.slo_violations
                   + weights.churn_weight * abs(applied))
        self.recorder.record(stats, applied)
        truncated = self.sim.done
        info = self._info(applied, stats)
        if truncated:
            info["episode_metrics"] = self.recorder.summary(self.sim)
        return self._obs(), float(reward), False, truncated, info

    def run_day(self, policy, start_s: float) -> dict:
        """Replay one episode (a day by default) from start_s under a reference policy, i.e. anything with reset() and act(sim)

        Scored exactly like the RL agents. Returns the episode metrics and the total reward.
        """
        self.reset(options={"start_s": start_s})
        policy.reset()
        total_reward = 0.0
        while True:
            _, reward, _, truncated, info = self.apply_delta(policy.act(self.sim))
            total_reward += reward
            if truncated:
                return {**info["episode_metrics"], "return": total_reward}
