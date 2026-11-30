"""Gymnasium environment wrapping the endpoint simulator

MDP summary:
    * Step: one decision interval (default 30 s)
    * Action: Discrete(3) -> {0: remove a replica, 1: hold, 2: add a replica}
    * Observation: [queue length, batch occupancy, warm replicas, warming replicas, request rate, token rate, sin(time of day), cos(time of day)]
    * Reward: -(replica cost + SLO penalty + churn penalty) for the interval
    * Episodes: one day of trace. The task is continuing, so the episode end is a time limit: `truncated=True`, `terminated` is always False
"""
import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from .config import EnvConfig
from .metrics import EpisodeRecorder
from .simulator import EndpointSimulator
from .trace import Trace

ACTION_TO_DELTA = (-1, 0, 1)

# Rough scales so every observation feature is O(1). Adjust once the real trace is in
OBS_SCALE = np.array([100.0, 1.0, 10.0, 10.0, 10.0, 20000.0, 1.0, 1.0], dtype=np.float32)


class AutoscalerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, trace: Trace, cfg: EnvConfig | None = None, day_starts: list[int] | None = None,
                 normalize_obs: bool = True):
        """
        trace: per-request trace to replay
        day_starts: start times (s) an episode may begin at (e.g. train days only)
            Defaults to every full day in the trace, or 0 if the trace is shorter than a day
        """
        super().__init__()
        self.trace = trace
        self.cfg = cfg or EnvConfig()
        self.day_starts = day_starts if day_starts is not None else (trace.day_starts() or [0])
        self.normalize_obs = normalize_obs
        self.action_space = spaces.Discrete(3)
        
        low = np.array([0, 0, 0, 0, 0, 0, -1, -1], dtype=np.float32)
        high = np.full(8, 1e6, dtype=np.float32)
        high[6:] = 1.0
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.sim: EndpointSimulator | None = None
        self.recorder: EpisodeRecorder | None = None
        self._last_rates = (0.0, 0.0)

    def _obs(self) -> np.ndarray:
        sim = self.sim
        sod = self.trace.second_of_day(sim.t)
        angle = 2 * math.pi * sod / 86400
        obs = np.array([
            sim.queued,
            sim.utilization,
            sim.warm,
            len(sim.warming_replicas),
            self._last_rates[0],
            self._last_rates[1],
            math.sin(angle),
            math.cos(angle),
        ], dtype=np.float32)
        if self.normalize_obs:
            obs[:6] = obs[:6] / OBS_SCALE[:6]
        return obs

    def _info(self, applied: int = 0, stats=None) -> dict:
        sim = self.sim
        info = {
            "t": sim.t,
            "replicas": sim.total_replicas,
            "warm": sim.warm,
            "queued": sim.queued,
            "utilization": sim.utilization,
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
        delta = ACTION_TO_DELTA[int(action)]
        applied = self.sim.scale(delta)
        stats = self.sim.run_interval()

        delta_t = self.cfg.sim.decision_interval_s
        self._last_rates = (stats.arrivals / delta_t, stats.arrival_tokens / delta_t)

        reward = self.cfg.reward
        avg_replicas = stats.replica_seconds / delta_t
        reward = -(reward.replica_cost * avg_replicas
                   + reward.slo_weight * stats.slo_violations
                   + reward.churn_weight * abs(applied))
        self.recorder.record(stats, applied, self.sim.total_replicas)
        truncated = self.sim.done
        info = self._info(applied, stats)
        if truncated:
            info["episode_metrics"] = self.recorder.summary(self.sim)
        return self._obs(), float(reward), False, truncated, info
