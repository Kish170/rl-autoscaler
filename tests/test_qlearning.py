"""Q-learning checks. Run with:  python -m pytest -q"""
import math
import numpy as np
import pandas as pd
from agents.qlearning import HOLD, QLearningAgent
from autoscaler.config import EnvConfig, QLearningConfig, SimConfig
from autoscaler.env import (N_OBS, OBS_BACKLOG, OBS_COS_TOD, OBS_SIN_TOD, OBS_WARM, OBS_WARMING, OBS_WEEKEND,
                            AutoscalerEnv)
from autoscaler.trace import Trace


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
    no_weekend = QLearningAgent(SimConfig(max_replicas=16), QLearningConfig(use_weekend=False))
    assert bins(no_weekend, make_obs(weekend=1.0))[4] == 0
    assert no_weekend.n_states * 2 == agent.n_states


def test_table_has_one_row_per_state_and_three_actions():
    agent = QLearningAgent(SimConfig(max_replicas=16))
    assert agent.n_states == 5 * 17 * 6 * 2 * 2
    assert agent.q.shape == (agent.n_states, 3)


def test_update_matches_the_hand_calculation():
    agent = QLearningAgent(SimConfig())
    agent.q[1] = [1.0, 3.0, 2.0]
    # target = -5 + 0.99 * max(1, 3, 2) = -2.03, and the entry moves 0.1 of the way from 0
    agent.update(0, 2, -5.0, 1)
    assert np.isclose(agent.q[0, 2], -0.203)
    # a terminal step does not bootstrap: target = -5
    agent.update(2, 0, -5.0, 1, terminated=True)
    assert np.isclose(agent.q[2, 0], -0.5)


def test_greedy_prefers_hold_on_ties():
    agent = QLearningAgent(SimConfig())
    assert agent.greedy_action(0) == HOLD
    agent.q[0] = [0.0, 0.0, -1.0]
    assert agent.greedy_action(0) == HOLD
    agent.q[0] = [0.0, -1.0, 0.0]
    assert agent.greedy_action(0) == 0
    agent.q[0] = [-2.0, -1.0, -0.5]
    assert agent.greedy_action(0) == 2


def test_epsilon_decays_over_the_first_60_percent():
    agent = QLearningAgent(SimConfig())
    assert agent.epsilon(0, 200) == 1.0
    assert np.isclose(agent.epsilon(60, 200), 0.525)
    assert np.isclose(agent.epsilon(120, 200), 0.05)
    assert np.isclose(agent.epsilon(199, 200), 0.05)


def test_training_runs_and_fills_the_table():
    rng = np.random.default_rng(1)
    n = rng.poisson(20 * 3600)
    trace = Trace(pd.Timestamp("2024-05-10", tz="UTC"), np.sort(rng.uniform(0, 3600, n)),
                  rng.integers(100, 4000, n), rng.integers(1, 60, n))
    cfg = EnvConfig()
    cfg.episode_s = 3600
    agent = QLearningAgent(cfg.sim)
    returns = agent.train(AutoscalerEnv(trace, cfg), n_episodes=3, seed=0)
    assert len(returns) == 3 and all(r < 0 for r in returns)
    assert np.count_nonzero(agent.q) > 0
