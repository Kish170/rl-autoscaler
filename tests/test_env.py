"""Sanity checks. Run with:  python -m pytest -q  or  python tests/test_env.py"""
import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env
from autoscaler.config import EnvConfig, SimConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.simulator import EndpointSimulator
from autoscaler.trace import Trace

START = pd.Timestamp("2024-05-10", tz="UTC")


def random_trace(hours: float = 24, rate: float = 20.0, seed: int = 1) -> Trace:
    """Tiny Poisson trace so the tests don't depend on the real data files"""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * hours * 3600)
    t = np.sort(rng.uniform(0, hours * 3600, n))
    return Trace(START, t, rng.integers(100, 4000, n), rng.integers(1, 60, n))


def hand_trace(arrivals, ctx, gen) -> Trace:
    return Trace(START, np.asarray(arrivals, float), np.asarray(ctx), np.asarray(gen))


def short_cfg(hours: float = 2) -> EnvConfig:
    cfg = EnvConfig()
    cfg.episode_s = int(hours * 3600)
    return cfg


def test_gymnasium_api():
    check_env(AutoscalerEnv(random_trace(), short_cfg()), skip_render_check=True)


def test_episode_truncates_and_never_terminates():
    env = AutoscalerEnv(random_trace(), short_cfg(1))
    env.reset(seed=0)
    steps = 0
    while True:
        _, r, terminated, truncated, info = env.step(1)
        steps += 1
        assert not terminated and r <= 0
        if truncated:
            break
    assert steps == 3600 // env.cfg.sim.decision_interval_s
    assert "episode_metrics" in info


def test_lone_request_timing_is_exact():
    cfg = SimConfig(initial_replicas=1)
    sim = EndpointSimulator(cfg, hand_trace([10.25], [2000], [21]), 0, 60)
    sim.run_interval()
    sim.run_interval()
    s = cfg.service
    prefill = float(s.prefill_s(2000))
    step = s.decode_step_s(1, 2000 + 21 / 2)
    assert np.isclose(sim.ttft[0], prefill)
    assert np.isclose(sim.e2e[0], prefill + 20 * step)


def test_full_replica_makes_request_wait_until_a_slot_frees():
    cfg = SimConfig(initial_replicas=1, batch_cap=1)
    sim = EndpointSimulator(cfg, hand_trace([0.0, 0.1], [1000, 1000], [50, 50]), 0, 60)
    sim.run_interval()
    first_finish = sim.e2e[0]
    wait = first_finish - 0.1
    assert np.isclose(sim.ttft[1], wait + float(cfg.service.prefill_s(1000)))


def test_more_replicas_means_fewer_violations():
    trace = random_trace(rate=150)

    def violations(n):
        cfg = short_cfg(2)
        cfg.sim.initial_replicas = n
        env = AutoscalerEnv(trace, cfg)
        env.reset(options={"start_s": 3600})
        while True:
            _, _, _, truncated, info = env.step(1)
            if truncated:
                return info["episode_metrics"]["slo_violation_rate"]

    assert violations(1) > violations(8)


def test_cold_start_delays_capacity():
    cfg = short_cfg()
    env = AutoscalerEnv(random_trace(), cfg)
    env.reset(options={"start_s": 0})
    warm_before = env.sim.warm
    env.step(2)
    assert env.sim.warm == warm_before and len(env.sim.warming_replicas) == 1
    for _ in range(int(np.ceil(cfg.sim.cold_start_s / cfg.sim.decision_interval_s))):
        env.step(1)
    assert env.sim.warm == warm_before + 1


def test_trace_scaling_changes_volume():
    tr = random_trace(hours=1)
    assert abs(len(tr.scaled(0.5)) / len(tr) - 0.5) < 0.02
    assert abs(len(tr.scaled(2.0)) / len(tr) - 2.0) < 0.02
    assert np.all(np.diff(tr.scaled(2.0).arrival_s) >= 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
