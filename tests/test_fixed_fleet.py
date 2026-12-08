"""Checks for fixed-fleet runs and the compact trace copy. Run with: python -m pytest -q"""
import os
import numpy as np
import pandas as pd
from autoscaler.config import EnvConfig, SimConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.fixed_fleet import code_hash, is_current, simulate_fixed_fleet
from autoscaler.policies import StaticPolicy
from autoscaler.trace import Trace, load_trace, load_trace_compact

START = pd.Timestamp("2024-05-10", tz="UTC")


def random_trace(start_s: float, end_s: float, n: int = 20_000, seed: int = 1) -> Trace:
    rng = np.random.default_rng(seed)
    return Trace(START, np.sort(rng.uniform(start_s, end_s, n)), rng.integers(100, 4000, n), rng.integers(1, 60, n))


def test_fixed_fleet_violations_add_up_to_the_episode_metrics():
    # 20,000 requests in the day's last hour overload one replica: late at admission, late while queued, still queued at the end
    violations, summary = simulate_fixed_fleet(random_trace(82_800, 86_400), SimConfig(), day=0, replicas=1)
    assert len(violations) == 2880 and summary["unserved_overdue"] > 0
    assert violations.sum() == round(summary["slo_violation_rate"] * summary["requests"])


def test_a_static_policy_through_the_env_matches_the_fixed_fleet_run():
    # one replica is overloaded by the last hour's 20,000 requests, so violations and overdue requests must match too
    trace = random_trace(82_800, 86_400)
    _, cached = simulate_fixed_fleet(trace, SimConfig(), day=0, replicas=1)
    cfg = EnvConfig()
    cfg.sim.initial_replicas = 1
    replayed = AutoscalerEnv(trace, cfg).run_day(StaticPolicy(1), start_s=0)
    assert cached["unserved_overdue"] > 0
    for key in ("slo_violation_rate", "worst_hour_violation_rate", "replica_minutes", "unserved_overdue"):
        assert replayed[key] == cached[key], key


def test_fixed_fleet_can_exceed_the_default_replica_budget():
    _, summary = simulate_fixed_fleet(random_trace(0, 86_400), SimConfig(), day=0, replicas=SimConfig().max_replicas + 10)
    assert summary["replica_minutes"] == (SimConfig().max_replicas + 10) * 1440


def write_parquet(path, contexts) -> None:
    n = len(contexts)
    timestamps = START + pd.to_timedelta(np.arange(n, dtype=float), unit="s")
    pd.DataFrame({"timestamp": timestamps, "context_tokens": contexts, "generated_tokens": np.arange(1, n + 1)}).to_parquet(path)


def test_compact_copy_matches_the_parquet_trace(tmp_path):
    path = tmp_path / "tiny.parquet"
    write_parquet(path, contexts=np.random.default_rng(0).integers(100, 4000, 50))
    original, compact = load_trace(str(path)), load_trace_compact(str(path), cache_dir=tmp_path)
    assert np.array_equal(original.arrival_s, compact.arrival_s)
    assert np.array_equal(original.context_tokens, compact.context_tokens) and compact.start == original.start
    assert np.array_equal(original.generated_tokens, compact.generated_tokens)


def test_compact_copy_is_rewritten_when_the_parquet_is_newer(tmp_path):
    path = tmp_path / "tiny.parquet"
    write_parquet(path, contexts=[100, 200])
    load_trace_compact(str(path), cache_dir=tmp_path)
    write_parquet(path, contexts=[300, 400])
    later = (tmp_path / "tiny.npz").stat().st_mtime + 10
    os.utime(path, (later, later))
    assert list(load_trace_compact(str(path), cache_dir=tmp_path).context_tokens) == [300, 400]


STAMP = {"code_hash": "3f2a9c01b7de", "slo_ttft_s": 1.52, "trace_mtime_s": 1_700_000_000.0}


def test_cache_is_current_only_for_the_same_stamp(tmp_path):
    cache_file = tmp_path / "cache.npz"
    assert not is_current(cache_file, STAMP)
    np.savez(cache_file, violations=np.zeros(3), **STAMP)
    assert is_current(cache_file, STAMP)
    assert not is_current(cache_file, {**STAMP, "code_hash": "88e01c4d2f6a"})
    assert not is_current(cache_file, {**STAMP, "slo_ttft_s": 1.6})
    assert not is_current(cache_file, {**STAMP, "trace_mtime_s": 1_700_000_100.0})


def test_code_hash_changes_only_when_a_file_changes(tmp_path):
    files = (tmp_path / "simulator.py", tmp_path / "config.py")
    for path in files:
        path.write_text("x = 1\n")
    before = code_hash(files)
    assert code_hash(files) == before
    files[1].write_text("x = 2\n")
    assert code_hash(files) != before


def test_cache_with_an_older_stamp_format_is_not_current(tmp_path):
    np.savez(tmp_path / "cache.npz", simulator_version="abc1234", slo_ttft_s=1.52, trace_mtime_s=1_700_000_000.0)
    assert not is_current(tmp_path / "cache.npz", STAMP)
