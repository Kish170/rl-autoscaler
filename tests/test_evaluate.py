"""Evaluation script checks. Run with:  python -m pytest -q"""
import dataclasses
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from agents.qlearning import QLearningAgent, QLearningConfig
from autoscaler.config import EnvConfig
from autoscaler.evaluation import reference_policies, run_reference
from autoscaler.trace import load_trace

SCRIPTS = Path(__file__).parents[1] / "scripts"
spec = importlib.util.spec_from_file_location("evaluate", SCRIPTS / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


@pytest.fixture
def trace(tmp_path):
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
    return load_trace(str(path))


def short_cfg() -> EnvConfig:
    cfg = EnvConfig()
    cfg.episode_s = 3600
    return cfg


def test_saved_qlearning_run_is_found_and_evaluated(trace, tmp_path):
    cfg, ql = short_cfg(), QLearningConfig()
    cfg.reward.slo_weight = 0.32
    agent = QLearningAgent(cfg.sim, ql)
    agent.update(0, 2, -1.0, 0)
    agent.save(tmp_path / "qlearning_lam0.32_seed3")
    (tmp_path / "qlearning_lam0.32_seed3_config.json").write_text(json.dumps(
        {"args": {"seed": 3}, "env": dataclasses.asdict(cfg), "qlearning": dataclasses.asdict(ql)}))

    [run] = evaluate.find_agent_runs([str(tmp_path)], cfg)
    assert (run["kind"], run["seed"], run["slo_weight"]) == ("qlearning", 3, 0.32)
    row = evaluate.run_job(trace, cfg, run["kind"], run, 0)
    assert row["requests"] > 0 and row["return"] < 0
    assert 0 <= row["slo_violation_rate"] <= 1


def test_reference_policy_runs_by_name(trace):
    cfg = short_cfg()
    row = evaluate.run_job(trace, cfg, "reference", "hpa_tuned", 0)
    hpa_tuned = next(p for p in reference_policies(cfg) if p.name == "hpa_tuned")
    assert row == run_reference(trace, cfg, hpa_tuned, 0)


def test_a_run_trained_with_other_fleet_limits_is_refused(tmp_path):
    cfg = short_cfg()
    trained = dataclasses.replace(cfg, sim=dataclasses.replace(cfg.sim, max_replicas=20))
    (tmp_path / "ppo_lam0.1_seed0_config.json").write_text(json.dumps({"args": {"seed": 0}, "env": dataclasses.asdict(trained)}))
    with pytest.raises(SystemExit, match="max_replicas"):
        evaluate.find_agent_runs([str(tmp_path)], cfg)
