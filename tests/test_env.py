"""Sanity checks. Run with:  python -m pytest -q  or  python tests/test_env.py"""
import dataclasses
import math
import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env
from autoscaler.config import SERVICE_MODEL, TRAIN_DAYS, EnvConfig, RewardConfig, ServiceConfig, SimConfig
from autoscaler.env import (N_OBS, OBS_BACKLOG, OBS_COS_TOD, OBS_KV_OCC, OBS_REQ_RATE, OBS_SIN_TOD,
                            OBS_TOK_RATE, OBS_WAITING, OBS_WARM, OBS_WARMING, OBS_WEEKEND, AutoscalerEnv)
from autoscaler.metrics import EpisodeRecorder
from autoscaler.simulator import EndpointSimulator
from autoscaler.trace import DAY_S, Trace

START = pd.Timestamp("2024-05-10", tz="UTC")


def random_trace(hours: float = 24, rate: float = 20.0, seed: int = 1) -> Trace:
    """Tiny Poisson trace so the tests don't depend on the real data files"""
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * hours * 3600)
    t = np.sort(rng.uniform(0, hours * 3600, n))
    return Trace(START, t, rng.integers(100, 4000, n), rng.integers(1, 60, n))


def hand_trace(arrivals, ctx, gen) -> Trace:
    return Trace(START, np.asarray(arrivals, float), np.asarray(ctx), np.asarray(gen))


def small_kv_cfg(replicas: int) -> SimConfig:
    """Replicas whose KV budget holds exactly 3,000 tokens, so admission limits are easy to hit by hand"""
    cfg = SimConfig(initial_replicas=replicas, gpu_total_memory_gib=3000 / 2**30, gpu_memory_utilization=1.0,
                    model_params=0, kv_bytes_per_token=1)
    assert cfg.kv_budget_tokens == 3000
    return cfg


def short_cfg(hours: float = 2) -> EnvConfig:
    cfg = EnvConfig()
    cfg.episode_s = int(hours * 3600)
    cfg.sim.max_replicas, cfg.sim.initial_replicas = 16, 4
    return cfg


@pytest.mark.filterwarnings("ignore:.*maximum value is infinity")  # counts and rates have no upper limit, so inf is the true bound
def test_gymnasium_api():
    check_env(AutoscalerEnv(random_trace(), short_cfg()), skip_render_check=True)


def test_observations_stay_finite_over_an_overloaded_episode():
    cfg = short_cfg(1)
    cfg.sim.initial_replicas = 1
    env = AutoscalerEnv(random_trace(hours=1, rate=150), cfg)
    obs, _ = env.reset(options={"start_s": 0})
    truncated = False
    while not truncated:
        assert np.all(np.isfinite(obs)) and obs.shape == (N_OBS,)
        obs, _, _, truncated, _ = env.step(1)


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


def test_service_config_defaults_come_from_the_fitted_model():
    service = ServiceConfig()
    assert service.prefill_c1_s == SERVICE_MODEL["prefill"]["c1_s"]
    assert service.decode_c2_s == SERVICE_MODEL["decode"]["c2_s"]
    assert service.fit_max_batch == SimConfig().max_running_requests
    assert service.fit_max_context == 13312
    # a 2,000-token prompt takes c0 + c1 * 2000 + c2 * 2000^2 seconds to prefill
    c = SERVICE_MODEL["prefill"]
    assert np.isclose(service.prefill_s(2000), c["c0_s"] + c["c1_s"] * 2000 + c["c2_s"] * 2000 ** 2)


def test_kv_budget_matches_the_hand_calculation():
    cfg = SimConfig()
    assert cfg.kv_bytes_per_token == 128 * 1024
    assert cfg.kv_budget_tokens == 467_295


def test_replica_limits_keep_decode_batches_inside_the_fitted_range():
    cfg = SimConfig()
    assert cfg.kv_budget_tokens <= cfg.service.fit_max_kv_sum
    assert cfg.max_running_requests <= cfg.service.fit_max_batch


@pytest.mark.parametrize("limit, value, expected", [
    ("fit_max_context", 2000, 2),   # both requests (2,005 tokens each) are counted when the episode loads
    ("fit_max_batch", 1, 1),        # the second admission makes a batch of 2
    ("fit_max_kv_sum", 3000, 1),    # the second admission brings the batch context to ~4,000 tokens
])
def test_timing_formula_use_outside_the_fitted_range_is_counted(limit, value, expected):
    cfg = SimConfig(initial_replicas=1)
    setattr(cfg.service, limit, value)
    with pytest.warns(UserWarning, match="outside the range"):
        sim = EndpointSimulator(cfg, hand_trace([0.0, 0.1], [2000, 2000], [5, 5]), 0, 60)
        sim.run_interval()
    assert sim.out_of_fit_range == expected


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


def test_tpot_is_decode_time_per_output_token_after_the_first():
    cfg = SimConfig(initial_replicas=1)
    sim = EndpointSimulator(cfg, hand_trace([10.25], [2000], [21]), 0, 60)
    sim.run_interval()
    assert np.isclose(EpisodeRecorder().summary(sim)["p95_tpot_s"], cfg.service.decode_step_s(1, 2000 + 21 / 2))


def test_full_replica_makes_request_wait_until_a_slot_frees():
    cfg = SimConfig(initial_replicas=1, max_running_requests=1)
    sim = EndpointSimulator(cfg, hand_trace([0.0, 0.1], [1000, 1000], [50, 50]), 0, 60)
    sim.run_interval()
    first_finish = sim.e2e[0]
    wait = first_finish - 0.1
    assert np.isclose(sim.ttft[1], wait + float(cfg.service.prefill_s(1000)))


def test_observation_reports_raw_signals_by_name():
    cfg = short_cfg(1)
    cfg.sim.initial_replicas = 1
    cfg.sim.max_running_requests = 1
    # long replies keep the one slot busy for the whole interval, so requests 1 and 2 stay waiting
    ctx, gen = [1000, 1500, 2000], [11_000, 11_000, 11_000]
    env = AutoscalerEnv(hand_trace([1.0, 2.0, 3.0], ctx, gen), cfg)
    env.reset(options={"start_s": 0})
    obs, *_ = env.step(1)

    angle = 2 * math.pi * 30 / DAY_S
    assert obs.shape == (N_OBS,)
    assert obs[OBS_WAITING] == 2
    assert obs[OBS_BACKLOG] == 0.0
    assert np.isclose(obs[OBS_KV_OCC], (1000 + 11_000) / cfg.sim.kv_budget_tokens)
    assert obs[OBS_WARM] == 1 and obs[OBS_WARMING] == 0
    assert np.isclose(obs[OBS_REQ_RATE], 3 / 30)
    assert np.isclose(obs[OBS_TOK_RATE], (sum(ctx) + sum(gen)) / 30)
    assert np.isclose(obs[OBS_SIN_TOD], math.sin(angle)) and np.isclose(obs[OBS_COS_TOD], math.cos(angle))
    assert obs[OBS_WEEKEND] == 0
    assert env.sim.in_flight_per_replica == 3.0  # 1 running + 2 waiting on 1 warm replica


def test_weekend_flag_follows_the_calendar():
    trace = hand_trace([10.0, DAY_S + 10.0], [500, 500], [5, 5])
    assert [trace.is_weekend(d * DAY_S) for d in range(4)] == [False, True, True, False]
    env = AutoscalerEnv(trace, short_cfg(1))
    friday, _ = env.reset(options={"start_s": 0})
    saturday, _ = env.reset(options={"start_s": DAY_S})
    assert friday[OBS_WEEKEND] == 0 and saturday[OBS_WEEKEND] == 1


def test_initial_replicas_outside_the_budget_are_rejected():
    trace = hand_trace([1.0], [500], [5])
    with pytest.raises(ValueError, match="initial_replicas"):
        EndpointSimulator(SimConfig(initial_replicas=4, max_replicas=3), trace, 0, 60)
    with pytest.raises(ValueError, match="initial_replicas"):
        EndpointSimulator(SimConfig(initial_replicas=1, min_replicas=2), trace, 0, 60)


def test_prefills_on_one_replica_run_one_after_another():
    cfg = SimConfig(initial_replicas=1)
    sim = EndpointSimulator(cfg, hand_trace([0.0, 0.01], [2000, 2000], [5, 5]), 0, 60)
    sim.run_interval()
    prefill = float(cfg.service.prefill_s(2000))
    assert np.isclose(sim.ttft[0], prefill)
    assert np.isclose(sim.ttft[1], 2 * prefill - 0.01)


def test_router_picks_the_replica_whose_prefill_line_clears_soonest():
    cfg = SimConfig(initial_replicas=2)
    # A's long prefill occupies replica 0 and B takes replica 1, so C should queue behind the shorter B
    sim = EndpointSimulator(cfg, hand_trace([0.0, 0.01, 0.02], [8000, 1000, 1000], [5, 5, 5]), 0, 60)
    sim.run_interval()
    prefill_b = float(cfg.service.prefill_s(1000))
    assert np.isclose(sim.ttft[1], prefill_b)
    assert np.isclose(sim.ttft[2], (0.01 + prefill_b - 0.02) + prefill_b)


def test_request_that_does_not_fit_the_kv_budget_waits_in_the_global_queue():
    cfg = small_kv_cfg(replicas=1)
    # A holds 2,500 of the 3,000 tokens, so B (1,010) must wait for A to finish
    sim = EndpointSimulator(cfg, hand_trace([0.0, 0.1], [2000, 1000], [500, 10]), 0, 60)
    sim.run_interval()
    assert np.isclose(sim.ttft[1], (sim.e2e[0] - 0.1) + float(cfg.service.prefill_s(1000)))


def test_router_breaks_ties_between_clear_lines_by_fewer_requests():
    cfg = SimConfig(initial_replicas=2)
    # by t = 5 s both prefill lines are clear, but A is still decoding on replica 0
    sim = EndpointSimulator(cfg, hand_trace([0.0, 5.0], [1000, 1000], [10_000, 5]), 0, 60)
    sim.run_interval()
    assert sim.replicas_to_requests == {0: 1, 1: 0}


def test_draining_replica_finishes_its_prefill_line_before_it_is_deleted():
    cfg = SimConfig(initial_replicas=1, min_replicas=0, decision_interval_s=1)
    sim = EndpointSimulator(cfg, hand_trace([0.5, 0.5], [8000, 8000], [5, 5]), 0, 60)
    sim.run_interval()  # at t = 1 s request 1 is still waiting in the prefill line
    sim.scale(-1)
    assert sim.total_warm == 0 and sim.waiting == 1
    for _ in range(5):
        sim.run_interval()
    assert not np.isnan(sim.ttft).any()
    assert sim.replicas_to_requests == {}


def test_request_larger_than_the_kv_budget_is_rejected_up_front():
    cfg = small_kv_cfg(replicas=1)
    with pytest.raises(ValueError, match="KV budget"):
        EndpointSimulator(cfg, hand_trace([0.0], [4000], [5]), 0, 60)


def test_queued_request_goes_to_any_replica_with_room_once_the_head_moves():
    cfg = small_kv_cfg(replicas=2)
    # X and Y leave 300 tokens free on each replica: A fits nowhere, and B (fits replica 0) queues behind A.
    # When Y finishes, A should take replica 1 and B replica 0's clear line, rather than queue behind A
    sim = EndpointSimulator(cfg, hand_trace([0.0, 0.01, 0.05, 0.06], [2600, 2690, 1990, 240], [100, 10, 10, 10]), 0, 60)
    sim.run_interval()
    y_finish = 0.01 + sim.e2e[1]
    assert np.isclose(sim.ttft[2], (y_finish - 0.05) + float(cfg.service.prefill_s(1990)))
    assert np.isclose(sim.ttft[3], (y_finish - 0.06) + float(cfg.service.prefill_s(240)))


def test_signals_count_requests_waiting_in_prefill_lines():
    cfg = SimConfig(initial_replicas=1, decision_interval_s=1)
    sim = EndpointSimulator(cfg, hand_trace([0.9, 0.9, 0.9], [8000, 8000, 8000], [5, 5, 5]), 0, 60)
    sim.run_interval()  # at t = 1 s request 0 is prefilling and requests 1-2 wait in the line
    prefill = float(cfg.service.prefill_s(8000))
    assert sim.waiting == 2
    assert np.isclose(sim.prefill_backlog_s, 0.9 + 3 * prefill - 1.0)
    assert np.isclose(sim.kv_occupancy, 3 * 8005 / cfg.kv_budget_tokens)
    assert sim.in_flight_per_replica == 3


def test_prefill_busy_fraction_splits_prefills_across_intervals():
    # request 0 prefills inside the first 30 s; request 1 starts 0.1 s before the boundary; request 2 waits behind it
    cfg = SimConfig(initial_replicas=1)
    sim = EndpointSimulator(cfg, hand_trace([1.0, 29.9, 29.95], [8000, 8000, 8000], [5, 5, 5]), 0, 60)
    prefill = float(cfg.service.prefill_s(8000))
    sim.run_interval()
    assert np.isclose(sim.prefill_busy_fraction, (prefill + 0.1) / 30)
    sim.run_interval()
    assert np.isclose(sim.prefill_busy_fraction, (2 * prefill - 0.1) / 30)


def test_prefill_busy_fraction_leaves_out_draining_replicas():
    # 40 long prompts just before the boundary leave both lines busy well into the next interval
    cfg = SimConfig(initial_replicas=2)
    sim = EndpointSimulator(cfg, hand_trace(np.full(40, 29.0), np.full(40, 8000), np.full(40, 5)), 0, 60)
    sim.run_interval()
    sim.scale(-1)
    kept = sim.warm_replicas[0]
    backlog_s = sim.replicas_to_prefill_free_at[kept] - 30
    sim.run_interval()
    assert np.isclose(sim.prefill_busy_fraction, min(backlog_s, 30) / 30)


def test_worst_hour_counts_hours_from_the_episode_start_and_includes_overdue_requests():
    # episode hours are [1000, 4600) and [4600, 8200); the long request at 8180 still holds the KV budget at the end,
    # so the request at 8185 is overdue and unserved: hour 2 has 1 late of 3, hour 1 none
    cfg = dataclasses.replace(small_kv_cfg(1), slo_ttft_s=1.5)
    trace = hand_trace([3000.0, 4700.0, 8180.0, 8185.0], [500, 500, 1000, 1000], [5, 5, 1990, 5])
    sim = EndpointSimulator(cfg, trace, 1000, 7200)
    recorder = EpisodeRecorder()
    while not sim.done:
        recorder.record(sim.run_interval(), 0, sim.total_replicas)
    summary = recorder.summary(sim)
    assert summary["unserved_overdue"] == 1 and np.isclose(summary["worst_hour_violation_rate"], 1 / 3)


def test_interval_charges_add_up_to_the_episode_violation_count():
    cfg = SimConfig(initial_replicas=1)
    # one replica at 150 requests/s is badly overloaded, so requests are charged both at admission and while queued
    sim = EndpointSimulator(cfg, random_trace(hours=1, rate=150), 0, 3600)
    charged = 0
    while not sim.done:
        charged += sim.run_interval().slo_violations
    started = sim.ttft[~np.isnan(sim.ttft)]
    assert charged == int(np.sum(started > cfg.slo_ttft_s)) + sim.overdue_waiting()


def test_queued_request_is_charged_once_when_it_becomes_late():
    cfg = SimConfig(initial_replicas=1, max_running_requests=1)
    # A holds the only slot for ~53 s, so B queues, becomes late within seconds, and is admitted only after A finishes
    sim = EndpointSimulator(cfg, hand_trace([0.0, 1.0], [1000, 1000], [5_000, 5]), 0, 90)
    assert [sim.run_interval().slo_violations for _ in range(3)] == [1, 0, 0]
    assert sim.ttft[1] > cfg.slo_ttft_s


def test_request_never_admitted_is_still_charged_once():
    cfg = SimConfig(initial_replicas=1, max_running_requests=1)
    # A decodes for longer than the episode, so B is never admitted
    sim = EndpointSimulator(cfg, hand_trace([0.0, 1.0], [1000, 1000], [12_000, 5]), 0, 60)
    first, second = sim.run_interval(), sim.run_interval()
    assert (first.slo_violations, second.slo_violations) == (1, 0) and np.isnan(sim.ttft[1])
    assert sim.overdue_waiting() == 1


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


def test_apply_delta_moves_several_replicas_and_counts_all_of_them_as_churn():
    env = AutoscalerEnv(random_trace(), short_cfg(1))
    env.reset(options={"start_s": 0})
    _, _, _, _, info = env.apply_delta(3)
    assert info["applied_delta"] == 3 and env.sim.total_replicas == env.cfg.sim.initial_replicas + 3
    while not env.step(1)[3]:
        pass
    assert env.recorder.summary(env.sim)["churn"] == 3


def test_reward_is_replica_cost_plus_weighted_violations_plus_applied_churn():
    # unusual weights so a swapped or missing term shows; the +5 is clipped to +1 at max_replicas = 3
    cfg = short_cfg(1)
    cfg.reward = RewardConfig(replica_cost=2.0, slo_weight=0.3, churn_weight=0.7)
    cfg.sim.initial_replicas, cfg.sim.max_replicas = 2, 3
    env = AutoscalerEnv(random_trace(hours=1, rate=150), cfg)
    env.reset(options={"start_s": 0})
    violations = 0
    for delta in [0, 0, 5, 0, -1, 0]:
        _, reward, _, _, info = env.apply_delta(delta)
        expected = -(2.0 * info["replicas"] + 0.3 * info["slo_violations"] + 0.7 * abs(info["applied_delta"]))
        assert np.isclose(reward, expected)
        violations += info["slo_violations"]
    assert violations > 0


def test_step_is_apply_delta_with_one_replica():
    envs = [AutoscalerEnv(random_trace(), short_cfg(1)) for _ in range(2)]
    for env in envs:
        env.reset(options={"start_s": 0})
    by_step, by_delta = envs[0].step(2), envs[1].apply_delta(1)
    assert np.array_equal(by_step[0], by_delta[0]) and by_step[1:4] == by_delta[1:4]


def test_episodes_start_on_training_days_by_default():
    trace = hand_trace(np.linspace(10.0, 7 * DAY_S - 0.1, 1000), np.full(1000, 500), np.full(1000, 5))
    env = AutoscalerEnv(trace, short_cfg(1))
    starts = {env.reset(seed=seed)[1]["now_s"] for seed in range(50)}
    assert starts == {d * DAY_S for d in TRAIN_DAYS}


def test_cold_start_delays_capacity():
    cfg = short_cfg()
    env = AutoscalerEnv(random_trace(), cfg)
    env.reset(options={"start_s": 0})
    warm_before = env.sim.total_warm
    env.step(2)
    assert env.sim.total_warm == warm_before and len(env.sim.warming_replicas) == 1
    for _ in range(int(np.ceil(cfg.sim.cold_start_s / cfg.sim.decision_interval_s))):
        env.step(1)
    assert env.sim.total_warm == warm_before + 1


def test_seven_day_trace_has_seven_day_starts_even_when_scaled():
    trace = hand_trace(np.linspace(10.0, 7 * DAY_S - 0.1, 1000), np.full(1000, 500), np.full(1000, 5))
    assert trace.day_starts() == trace.scaled(2.0).day_starts() == [d * DAY_S for d in range(7)]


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
