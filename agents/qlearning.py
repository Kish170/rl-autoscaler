"""Tabular Q-learning agent over a discretized observation

State (one table row per combination):
    * backlog bin: 0 / up to 0.25T / up to 0.5T / up to T / over T, where T is the TTFT SLO
    * warm replicas: 0 to max_replicas
    * time of day: 6 four-hour buckets
    * warming flag: at least one replica in cold start
    * weekend flag: only when use_weekend is set, otherwise that axis has a single bin

Notes:
    * The env returns raw observations, so the backlog edges are in seconds
    * T is read from SimConfig.slo_ttft_s, which ticket 02 sets from measured TTFTs
"""
import math
import numpy as np
from autoscaler.config import SimConfig
from autoscaler.env import OBS_BACKLOG, OBS_COS_TOD, OBS_SIN_TOD, OBS_WARM, OBS_WARMING, OBS_WEEKEND

BACKLOG_EDGES_T = (0.0, 0.25, 0.5, 1.0)
N_TIME_BUCKETS = 6
N_ACTIONS = 3


class QLearningAgent:
    def __init__(self, cfg: SimConfig, use_weekend: bool = True):
        self.backlog_edges_s = np.array(BACKLOG_EDGES_T) * cfg.slo_ttft_s
        self.max_replicas = cfg.max_replicas
        self.use_weekend = use_weekend
        self.state_shape = (len(BACKLOG_EDGES_T) + 1, cfg.max_replicas + 1, N_TIME_BUCKETS, 2, 2 if use_weekend else 1)
        self.n_states = int(np.prod(self.state_shape))
        self.q = np.zeros((self.n_states, N_ACTIONS))

    def state(self, obs) -> int:
        """Table row for a raw observation"""
        # side="left" puts a backlog exactly on an edge in the lower bin, so backlog == T still counts as within T
        backlog = int(np.searchsorted(self.backlog_edges_s, obs[OBS_BACKLOG], side="left"))
        warm = min(int(obs[OBS_WARM]), self.max_replicas)
        angle = math.atan2(obs[OBS_SIN_TOD], obs[OBS_COS_TOD]) % (2 * math.pi)
        time_bucket = min(int(angle / (2 * math.pi) * N_TIME_BUCKETS), N_TIME_BUCKETS - 1)
        warming = int(obs[OBS_WARMING] > 0)
        weekend = int(obs[OBS_WEEKEND] > 0.5) if self.use_weekend else 0
        return int(np.ravel_multi_index((backlog, warm, time_bucket, warming, weekend), self.state_shape))
