"""PPO checks. Run with:  python -m pytest -q"""
import numpy as np
import pandas as pd
import pytest
from agents.ppo import PPOAgent, make_model, make_vec_env, save
from autoscaler.config import EnvConfig, PPOConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.trace import load_trace


@pytest.fixture
def trace_path(tmp_path):
    """Two hours of Poisson arrivals, written the way prepare_traces.py writes a real trace"""
    rng = np.random.default_rng(0)
    n = rng.poisson(5 * 7200)
    t = np.sort(rng.uniform(0, 7200, n))
    path = tmp_path / "tiny.parquet"
    pd.DataFrame({
        "timestamp": pd.Timestamp("2024-05-10", tz="UTC") + pd.to_timedelta(t, unit="s"),
        "context_tokens": rng.integers(100, 4000, n).astype("int32"),
        "generated_tokens": rng.integers(1, 60, n).astype("int32"),
    }).to_parquet(path)
    return str(path)


def short_cfg() -> EnvConfig:
    cfg = EnvConfig()
    cfg.episode_s = 3600
    return cfg


def test_saved_model_loads_with_frozen_normalization(trace_path, tmp_path):
    cfg, ppo = short_cfg(), PPOConfig(n_steps=64, batch_size=64, n_epochs=1)
    venv = make_vec_env(trace_path, cfg, [0], n_envs=2, seed=0, gamma=ppo.gamma, subprocess=False)
    model = make_model(venv, ppo, seed=0)
    model.learn(256)
    save(model, venv, tmp_path / "ppo")
    venv.close()

    env = AutoscalerEnv(load_trace(trace_path), cfg)
    agent = PPOAgent.load(tmp_path / "ppo", env)
    assert agent.vecnorm.training is False
    assert agent.vecnorm.norm_reward is False
    # the loaded stats are the trained ones, not a fresh VecNormalize
    assert np.allclose(agent.vecnorm.obs_rms.mean, venv.obs_rms.mean)
    obs, _ = env.reset(seed=0)
    agent.reset()
    assert agent.act(obs) in (0, 1, 2)


def test_act_does_not_update_the_stats(trace_path, tmp_path):
    cfg, ppo = short_cfg(), PPOConfig(n_steps=64, batch_size=64, n_epochs=1)
    venv = make_vec_env(trace_path, cfg, [0], n_envs=1, seed=0, gamma=ppo.gamma, subprocess=False)
    model = make_model(venv, ppo, seed=0)
    model.learn(64)
    save(model, venv, tmp_path / "ppo")

    env = AutoscalerEnv(load_trace(trace_path), cfg)
    agent = PPOAgent.load(tmp_path / "ppo", env)
    before = agent.vecnorm.obs_rms.mean.copy()
    obs, _ = env.reset(seed=0)
    for _ in range(5):
        obs, *_ = env.step(agent.act(obs))
    assert np.array_equal(agent.vecnorm.obs_rms.mean, before)
