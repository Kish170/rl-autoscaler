"""Tabular Q-learning agent over a discretized observation

    * State: prefill backlog relative to the TTFT SLO, warm replicas, time of day, whether a replica is warming,
      and how busy the warm replicas' prefill lines were (the load signal the HPA rule scales on)
    * Learns by one-step Q-learning while exploring, then acts greedily on the learned table
    * The table and its visit counts are saved, so the learned policy can be plotted state by state
"""
import math
from dataclasses import dataclass
import numpy as np
from autoscaler.config import SimConfig, calibrated
from autoscaler.env import OBS_BACKLOG, OBS_COS_TOD, OBS_PREFILL_BUSY, OBS_SIN_TOD, OBS_WARM, OBS_WARMING

BACKLOG_EDGES_T = (0.0, 0.25, 0.5, 1.0)
# spans the busy-fraction targets the HPA rule is tuned over, so the agent can tell idle replicas from nearly full ones
BUSY_EDGES = (0.5, 0.7, 0.9)
N_TIME_BUCKETS = 6
N_ACTIONS = 3
HOLD = 1


@dataclass
class QLearningConfig:
    """Tabular Q-learning settings; alpha, gamma and episodes come from scripts/tune_qlearning.py once it has run

    Epsilon falls linearly from epsilon_start to epsilon_end over the first epsilon_decay_fraction of the episodes, then stays at epsilon_end
    """
    alpha: float = calibrated("qlearning", "alpha", 0.1)
    gamma: float = calibrated("qlearning", "gamma", 0.99)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_fraction: float = 0.6
    episodes: int = calibrated("qlearning", "episodes", 200)


class QLearningAgent:
    def __init__(self, cfg: SimConfig, ql: QLearningConfig | None = None):
        self.ql = ql or QLearningConfig()
        self.backlog_edges_s = np.array(BACKLOG_EDGES_T) * cfg.slo_ttft_s
        self.max_replicas = cfg.max_replicas
        self.state_shape = (len(BACKLOG_EDGES_T) + 1, cfg.max_replicas + 1, N_TIME_BUCKETS, 2, len(BUSY_EDGES) + 1)
        self.n_states = int(np.prod(self.state_shape))
        self.q = np.zeros((self.n_states, N_ACTIONS))
        self.visits = np.zeros((self.n_states, N_ACTIONS), dtype=np.int64)

    def reset(self):
        """Nothing to clear between days; present so every policy shares the same interface"""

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
        busy = int(np.searchsorted(BUSY_EDGES, obs[OBS_PREFILL_BUSY], side="left"))
        return int(np.ravel_multi_index((backlog, warm, time_bucket, warming, busy), self.state_shape))

    def greedy_action(self, s: int) -> int:
        """Best action tried in state s; hold when nothing was tried there or on ties"""
        tried = self.visits[s] > 0
        if not tried.any():
            return HOLD
        # untried actions keep their initial 0, which beats any learned (negative) value, so they are masked out
        row = np.where(tried, self.q[s], -np.inf)
        return HOLD if row[HOLD] == row.max() else int(row.argmax())

    def epsilon(self, episode: int, n_episodes: int) -> float:
        """Chance of a random action in this episode: falls linearly, then stays at epsilon_end"""
        ql = self.ql
        progress = min(episode / (ql.epsilon_decay_fraction * n_episodes), 1.0)
        return ql.epsilon_start + progress * (ql.epsilon_end - ql.epsilon_start)

    def explore_action(self, s: int, epsilon: float, rng: np.random.Generator) -> int:
        """Training action: an action never tried in s if there is one, otherwise epsilon-greedy"""
        # rare states are the dangerous ones, and epsilon alone would leave some of their actions untried for good
        untried = np.flatnonzero(self.visits[s] == 0)
        if untried.size:
            return int(rng.choice(untried))
        if rng.random() < epsilon:
            return int(rng.integers(N_ACTIONS))
        return self.greedy_action(s)

    def update(self, s: int, a: int, reward: float, s_next: int, terminated: bool = False):
        """Move Q(s, a) toward the reward plus the discounted value of acting greedily from s_next"""
        # the greedy action's value, not the row max: in a visited state, an untried action still holds its
        # initial 0, which beats every learned (negative) value and would make steps into rare states look good
        future = self.q[s_next, self.greedy_action(s_next)]
        target = reward if terminated else reward + self.ql.gamma * future
        self.q[s, a] += self.ql.alpha * (target - self.q[s, a])
        self.visits[s, a] += 1

    def save(self, path_stem):
        """Write the table and visit counts to <path_stem>_q.npy and <path_stem>_visits.npy"""
        np.save(f"{path_stem}_q.npy", self.q)
        np.save(f"{path_stem}_visits.npy", self.visits)

    def load(self, path_stem):
        """Read a table and visit counts written by save, refusing ones built for a different state space"""
        q = np.load(f"{path_stem}_q.npy")
        visits = np.load(f"{path_stem}_visits.npy")
        if q.shape != self.q.shape or visits.shape != self.visits.shape:
            raise ValueError(f"saved table has shape {q.shape}, this agent expects {self.q.shape} "
                             "(trained with a different max_replicas or state bins?)")
        self.q, self.visits = q, visits

    def train(self, env, n_episodes: int | None = None, seed: int = 0) -> list[float]:
        """Train on env's episodes and return each episode's total reward (the learning curve)

        The days trained on are the env's day_starts, which default to the training days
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
                a = self.explore_action(s, eps, rng)
                obs, reward, terminated, truncated, _ = env.step(a)
                s_next = self.state(obs)
                # the day end is a time limit, not the end of the task, so truncated steps still bootstrap
                self.update(s, a, reward, s_next, terminated)
                s, total, done = s_next, total + reward, terminated or truncated
            returns.append(total)
        return returns
