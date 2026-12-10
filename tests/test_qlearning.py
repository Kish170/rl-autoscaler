"""Q-learning checks. Run with:  python -m pytest -q"""
import math
import numpy as np
import pandas as pd
import pytest
from agents.qlearning import HOLD, QLearningAgent, QLearningConfig
from autoscaler.config import EnvConfig, SimConfig
from autoscaler.env import (N_OBS, OBS_BACKLOG, OBS_COS_TOD, OBS_PREFILL_BUSY, OBS_SIN_TOD, OBS_WARM, OBS_WARMING,
                            AutoscalerEnv)
from autoscaler.trace import Trace

# the hand calculations use these settings, whatever tune_qlearning.py has written to calibration
HAND_SETTINGS = QLearningConfig(alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay_fraction=0.6)


def make_obs(backlog_s=0.0, warm=4, warming=0, hour=12.5, busy=0.0) -> np.ndarray:
    obs = np.zeros(N_OBS, dtype=np.float32)
    angle = 2 * math.pi * hour / 24
    obs[OBS_BACKLOG] = backlog_s
    obs[OBS_WARM] = warm
    obs[OBS_WARMING] = warming
    obs[OBS_SIN_TOD] = math.sin(angle)
    obs[OBS_COS_TOD] = math.cos(angle)
    obs[OBS_PREFILL_BUSY] = busy
    return obs


def bins(agent, obs) -> tuple:
    return tuple(int(i) for i in np.unravel_index(agent.state(obs), agent.state_shape))


def test_backlog_bins_including_the_edge_at_t():
    agent = QLearningAgent(SimConfig(slo_ttft_s=2.0))
    # T = 2 s, so the edges are 0 / 0.5 / 1 / 2 s, and a backlog on an edge falls in the lower bin
    cases = {0.0: 0, 0.3: 1, 0.5: 1, 0.9: 2, 1.0: 2, 1.5: 3, 2.0: 3, 2.01: 4, 50.0: 4}
    for backlog_s, expected in cases.items():
        assert bins(agent, make_obs(backlog_s=backlog_s))[0] == expected, backlog_s


def test_time_of_day_buckets():
    agent = QLearningAgent(SimConfig())
    cases = {0.5: 0, 3.5: 0, 5.0: 1, 12.5: 3, 23.5: 5}
    for hour, expected in cases.items():
        assert bins(agent, make_obs(hour=hour))[2] == expected, hour


def test_busy_bins_including_the_edges():
    agent = QLearningAgent(SimConfig())
    # edges 0.5 / 0.7 / 0.9; a busy fraction on an edge falls in the lower bin, like the backlog
    cases = {0.0: 0, 0.5: 0, 0.6: 1, 0.7: 1, 0.85: 2, 0.9: 2, 0.95: 3, 1.0: 3}
    for busy, expected in cases.items():
        assert bins(agent, make_obs(busy=busy))[4] == expected, busy


def test_replica_and_warming_axes():
    agent = QLearningAgent(SimConfig(max_replicas=16))
    assert agent.state_shape == (5, 17, 6, 2, 4)
    assert bins(agent, make_obs(warm=7, warming=0))[1:4] == (7, 3, 0)
    assert bins(agent, make_obs(warm=16, warming=2))[1:4] == (16, 3, 1)


def test_update_matches_the_hand_calculation():
    agent = QLearningAgent(SimConfig(), HAND_SETTINGS)
    agent.visits[1] = 1
    agent.q[1] = [-30.0, -10.0, -20.0]
    # target = -5 + 0.99 * (-10) = -14.9, and the entry moves 0.1 of the way from 0
    agent.update(0, 2, -5.0, 1)
    assert np.isclose(agent.q[0, 2], -1.49)
    # a terminal step does not bootstrap: target = -5
    agent.update(2, 0, -5.0, 1, terminated=True)
    assert np.isclose(agent.q[2, 0], -0.5)


def test_update_bootstraps_from_the_greedy_action_not_an_untried_zero():
    agent = QLearningAgent(SimConfig(), HAND_SETTINGS)
    agent.visits[1] = [0, 2, 3]
    agent.q[1] = [0.0, -40.0, -30.0]
    # remove was never tried, so the next state is worth its greedy action (add, -30), not 0
    agent.update(0, 1, -5.0, 1)
    assert np.isclose(agent.q[0, 1], 0.1 * (-5.0 + 0.99 * -30.0))


def test_explore_action_tries_untried_actions_then_is_epsilon_greedy():
    agent = QLearningAgent(SimConfig())
    rng = np.random.default_rng(0)
    agent.visits[0] = [5, 0, 5]
    assert all(agent.explore_action(0, 0.0, rng) == HOLD for _ in range(10))
    agent.visits[0] = [5, 5, 5]
    agent.q[0] = [-3.0, -2.0, -1.0]
    assert agent.explore_action(0, 0.0, rng) == 2
    assert {agent.explore_action(0, 1.0, rng) for _ in range(50)} == {0, 1, 2}


def test_greedy_prefers_hold_on_ties_and_unvisited_states():
    agent = QLearningAgent(SimConfig())
    agent.q[0] = [5.0, -1.0, 5.0]
    assert agent.greedy_action(0) == HOLD  # nothing tried yet, whatever the table says
    agent.visits[0] = 1
    agent.q[0] = [-1.0, -1.0, -2.0]
    assert agent.greedy_action(0) == HOLD
    agent.q[0] = [-1.0, -2.0, -1.5]
    assert agent.greedy_action(0) == 0
    agent.q[0] = [-2.0, -1.0, -0.5]
    assert agent.greedy_action(0) == 2


def test_greedy_ignores_untried_actions():
    agent = QLearningAgent(SimConfig())
    # only remove and hold were tried; add still has its initial 0, which would otherwise win
    agent.visits[0] = [3, 4, 0]
    agent.q[0] = [-2.0, -1.0, 0.0]
    assert agent.greedy_action(0) == HOLD


def test_act_uses_the_state_of_the_observation():
    agent = QLearningAgent(SimConfig())
    obs = make_obs(backlog_s=5.0, warm=3)
    s = agent.state(obs)
    agent.visits[s] = 1
    agent.q[s] = [-3.0, -2.0, -1.0]
    agent.reset()
    assert agent.act(obs) == 2
    assert agent.act(make_obs(backlog_s=0.0, warm=3)) == HOLD


def test_save_and_load_round_trip(tmp_path):
    agent = QLearningAgent(SimConfig())
    agent.update(7, 0, -3.0, 8)
    agent.save(tmp_path / "agent")
    loaded = QLearningAgent(SimConfig())
    loaded.load(tmp_path / "agent")
    assert np.array_equal(loaded.q, agent.q) and np.array_equal(loaded.visits, agent.visits)
    with pytest.raises(ValueError):
        QLearningAgent(SimConfig(max_replicas=8)).load(tmp_path / "agent")


def test_epsilon_decays_over_the_first_60_percent():
    agent = QLearningAgent(SimConfig(), HAND_SETTINGS)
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
    # 1 h episodes are 120 decisions, and every decision is one visit
    cfg.episode_s = 3600
    agent = QLearningAgent(cfg.sim)
    returns = agent.train(AutoscalerEnv(trace, cfg), n_episodes=3, seed=0)
    assert len(returns) == 3 and all(r < 0 for r in returns)
    assert agent.visits.sum() == 3 * 3600 // cfg.sim.decision_interval_s
