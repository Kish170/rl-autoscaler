"""Train the tabular Q-learning agent on the training days of the code trace

    * One episode is one training day picked at random
    * Trains every calibrated SLO weight for each seed, in parallel, or only the SLO weight given

Usage:
    * python scripts/train_qlearning.py
    * python scripts/train_qlearning.py --slo-weight 0.1 --seeds 3 4

Notes:
    * Writes to results/qlearning/, one set of files per run named qlearning_lam<slo weight>_seed<seed>:
      the table and visit counts (.npy), the learning curve (_curve.csv) and every setting used (_config.json)
"""
import argparse
import dataclasses
import json
from pathlib import Path
import pandas as pd
from agents.qlearning import QLearningAgent, QLearningConfig
from autoscaler.config import EnvConfig, calibrated
from autoscaler.env import AutoscalerEnv
from autoscaler.fixed_fleet import run_in_parallel, trace_path
from autoscaler.trace import Trace

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "qlearning"
# 3 seeds per weight show the spread between training runs at a manageable training cost
SEEDS = (0, 1, 2)


def train_one(trace: Trace, slo_weight: float, seed: int) -> str:
    """Train one agent on the training days, save it and its learning curve, and return a one-line summary"""
    cfg = EnvConfig()
    cfg.reward = dataclasses.replace(cfg.reward, slo_weight=slo_weight)
    ql = QLearningConfig()
    agent = QLearningAgent(cfg.sim, ql)
    returns = agent.train(AutoscalerEnv(trace, cfg), seed=seed)

    name = f"qlearning_lam{slo_weight:g}_seed{seed}"
    agent.save(OUT_DIR / name)
    pd.DataFrame({
        "episode": range(len(returns)),
        "return": returns,
        "epsilon": [agent.epsilon(e, len(returns)) for e in range(len(returns))],
    }).to_csv(OUT_DIR / f"{name}_curve.csv", index=False)
    run_config = {"args": {"slo_weight": slo_weight, "seed": seed}, "env": dataclasses.asdict(cfg),
                  "qlearning": dataclasses.asdict(ql)}
    (OUT_DIR / f"{name}_config.json").write_text(json.dumps(run_config, indent=2))
    visited = int((agent.visits.sum(axis=1) > 0).sum())
    last = pd.Series(returns).tail(20).mean()
    return f"{name}: mean return of the last 20 episodes {last:.0f}, visited {visited} of {agent.n_states} states"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slo-weight", type=float, help="train only this SLO weight (default: every calibrated one)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()

    weights = [args.slo_weight] if args.slo_weight is not None else calibrated("reward", "slo_weights", None)
    if weights is None:
        raise SystemExit("no calibrated SLO weights; run scripts/sweep_lambda.py first")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(weight, seed) for weight in weights for seed in args.seeds]
    print(f"training {len(jobs)} Q-learning runs ({QLearningConfig().episodes} episodes each)")
    for summary in run_in_parallel(train_one, jobs, trace_path("code")):
        print(summary)
    print(f"written to {OUT_DIR}")


if __name__ == "__main__":
    main()
