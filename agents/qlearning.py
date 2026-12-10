"""Tabular Q-learning agent over a discretized observation

State (one table row per combination):
    * backlog bin: 0 / up to 0.25T / up to 0.5T / up to T / over T, where T is the TTFT SLO
    * warm replicas: 0 to max_replicas
    * time of day: 6 four-hour buckets
    * warming flag: at least one replica in cold start
    * weekend flag: only when QLearningConfig.use_weekend is set, otherwise that axis has a single bin

Training is one-step Q-learning with epsilon-greedy exploration; settings live in QLearningConfig.

Notes:
    * The env returns raw observations, so the backlog edges are in seconds
    * T is read from SimConfig.slo_ttft_s, which ticket 02 sets from measured TTFTs
    * The day end is a time limit, not a terminal state, so truncated steps still bootstrap from the next state
"""
import math
import numpy as np
from autoscaler.config import QLearningConfig, SimConfig
from autoscaler.env import OBS_BACKLOG, OBS_COS_TOD, OBS_SIN_TOD, OBS_WARM, OBS_WARMING, OBS_WEEKEND

BACKLOG_EDGES_T = (0.0, 0.25, 0.5, 1.0)
N_TIME_BUCKETS = 6
N_ACTIONS = 3
HOLD = 1


class QLearningAgent:
    def __init__(self, cfg: SimConfig, ql: QLearningConfig | None = None):
        self.ql = ql or QLearningConfig()
        self.backlog_edges_s = np.array(BACKLOG_EDGES_T) * cfg.slo_ttft_s
        self.max_replicas = cfg.max_replicas
        self.state_shape = (len(BACKLOG_EDGES_T) + 1, cfg.max_replicas + 1, N_TIME_BUCKETS, 2,
                            2 if self.ql.use_weekend else 1)
        self.n_states = int(np.prod(self.state_shape))
        self.q = np.zeros((self.n_states, N_ACTIONS))
        self.visits = np.zeros((self.n_states, N_ACTIONS), dtype=np.int64)

    def reset(self):
        pass

    def act(self, obs) -> int:
        """Greedy action index (0 remove, 1 hold, 2 add) for a raw observation"""
        return self.greedy_action(self.state(obs))

    def state(self, obs) -> int:
        """Table row for a raw observation"""
        # side="left" puts a backlog exactly on an edge in the lower bin, so backlog == T still counts as within T
        backlog = int(np.searchsorted(self.backlog_edges_s, obs[OBS_BACKLOG], side="left"))
        warm = min(int(obs[OBS_WARM]), self.max_replicas)
        angle = math.atan2(obs[OBS_SIN_TOD], obs[OBS_COS_TOD]) % (2 * math.pi)
        time_bucket = min(int(angle / (2 * math.pi) * N_TIME_BUCKETS), N_TIME_BUCKETS - 1)
        warming = int(obs[OBS_WARMING] > 0)
        weekend = int(obs[OBS_WEEKEND] > 0.5) if self.ql.use_weekend else 0
        return int(np.ravel_multi_index((backlog, warm, time_bucket, warming, weekend), self.state_shape))

    def greedy_action(self, s: int) -> int:
        """Best action tried in state s; hold when nothing was tried there or on ties"""
        tried = self.visits[s] > 0
        if not tried.any():
            return HOLD
        # untried actions keep their initial 0, which beats any learned (negative) value, so they are masked out
        row = np.where(tried, self.q[s], -np.inf)
        return HOLD if row[HOLD] == row.max() else int(row.argmax())

    def epsilon(self, episode: int, n_episodes: int) -> float:
        ql = self.ql
        progress = min(episode / (ql.epsilon_decay_fraction * n_episodes), 1.0)
        return ql.epsilon_start + progress * (ql.epsilon_end - ql.epsilon_start)

    def update(self, s: int, a: int, reward: float, s_next: int, terminated: bool = False):
        target = reward if terminated else reward + self.ql.gamma * self.q[s_next].max()
        self.q[s, a] += self.ql.alpha * (target - self.q[s, a])
        self.visits[s, a] += 1

    def save(self, path_stem):
        """Write the table and visit counts to <path_stem>_q.npy and <path_stem>_visits.npy"""
        np.save(f"{path_stem}_q.npy", self.q)
        np.save(f"{path_stem}_visits.npy", self.visits)

    def load(self, path_stem):
        q = np.load(f"{path_stem}_q.npy")
        visits = np.load(f"{path_stem}_visits.npy")
        if q.shape != self.q.shape or visits.shape != self.visits.shape:
            raise ValueError(f"saved table has shape {q.shape}, this agent expects {self.q.shape} "
                             "(trained with a different max_replicas or use_weekend?)")
        self.q, self.visits = q, visits

    def train(self, env, n_episodes: int | None = None, seed: int = 0, on_episode=None) -> list[float]:
        """Train on env's episodes and return each episode's total reward (the learning curve)

        The days trained on are the env's day_starts, so pass an env restricted to the training days
        on_episode(episode, total_reward, epsilon), if given, is called after every episode
        """
        n_episodes = n_episodes or self.ql.episodes
        rng = np.random.default_rng(seed)
        returns = []
        for episode in range(n_episodes):
            obs, _ = env.reset(seed=seed if episode == 0 else None)
            s = self.state(obs)
            eps = self.epsilon(episode, n_episodes)
            total, done = 0.0, False
            while not done:
                a = int(rng.integers(N_ACTIONS)) if rng.random() < eps else self.greedy_action(s)
                obs, reward, terminated, truncated, _ = env.step(a)
                s_next = self.state(obs)
                self.update(s, a, reward, s_next, terminated)
                s, total, done = s_next, total + reward, terminated or truncated
            returns.append(total)
            if on_episode is not None:
                on_episode(episode, total, eps)
        return returns
