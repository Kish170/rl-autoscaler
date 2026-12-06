"""Q-learning checks. Run with:  python -m pytest -q"""
import math
import numpy as np
from agents.qlearning import QLearningAgent
from autoscaler.config import SimConfig
from autoscaler.env import N_OBS, OBS_BACKLOG, OBS_COS_TOD, OBS_SIN_TOD, OBS_WARM, OBS_WARMING, OBS_WEEKEND


def make_obs(backlog_s=0.0, warm=4, warming=0, hour=12.5, weekend=0.0) -> np.ndarray:
    obs = np.zeros(N_OBS, dtype=np.float32)
    angle = 2 * math.pi * hour / 24
    obs[OBS_BACKLOG] = backlog_s
    obs[OBS_WARM] = warm
    obs[OBS_WARMING] = warming
    obs[OBS_SIN_TOD] = math.sin(angle)
    obs[OBS_COS_TOD] = math.cos(angle)
    obs[OBS_WEEKEND] = weekend
    return obs


def bins(agent, obs) -> tuple:
    return tuple(int(i) for i in np.unravel_index(agent.state(obs), agent.state_shape))


def test_backlog_bins_including_the_edge_at_t():
    agent = QLearningAgent(SimConfig(slo_ttft_s=2.0))
    # T = 2 s, so the edges are 0 / 0.5 / 1 / 2 s, and a backlog on an edge falls in the lower bin
    cases = {0.0: 0, 0.3: 1, 0.5: 1, 0.9: 2, 1.0: 2, 1.5: 3, 2.0: 3, 2.01: 4, 50.0: 4}
    for backlog_s, expected in cases.items():
        assert bins(agent, make_obs(backlog_s=backlog_s))[0] == expected, backlog_s


def test_backlog_edges_follow_t_from_config():
    agent = QLearningAgent(SimConfig(slo_ttft_s=4.0))
    assert bins(agent, make_obs(backlog_s=3.0))[0] == 3
    assert bins(agent, make_obs(backlog_s=4.5))[0] == 4


def test_time_of_day_buckets():
    agent = QLearningAgent(SimConfig())
    cases = {0.5: 0, 3.5: 0, 5.0: 1, 12.5: 3, 23.5: 5}
    for hour, expected in cases.items():
        assert bins(agent, make_obs(hour=hour))[2] == expected, hour


def test_replica_warming_and_weekend_axes():
    agent = QLearningAgent(SimConfig(max_replicas=16))
    assert bins(agent, make_obs(warm=7, warming=0, weekend=0.0))[1:] == (7, 3, 0, 0)
    assert bins(agent, make_obs(warm=16, warming=2, weekend=1.0))[1:] == (16, 3, 1, 1)
    no_weekend = QLearningAgent(SimConfig(max_replicas=16), use_weekend=False)
    assert bins(no_weekend, make_obs(weekend=1.0))[4] == 0
    assert no_weekend.n_states * 2 == agent.n_states


def test_table_has_one_row_per_state_and_three_actions():
    agent = QLearningAgent(SimConfig(max_replicas=16))
    assert agent.n_states == 5 * 17 * 6 * 2 * 2
    assert agent.q.shape == (agent.n_states, 3)
