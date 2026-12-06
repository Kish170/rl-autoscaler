"""Train the tabular Q-learning agent on training days of a trace

Each episode is one training day picked at random. Writes to --out-dir:
    * <name>_q.npy and <name>_visits.npy: the learned table and per-state, per-action visit counts
    * <name>_curve.csv: total reward and epsilon per episode (the learning curve)
    * <name>_config.json: every setting the run used

Usage:
    * python scripts/train_qlearning.py data/processed/code.parquet --seed 0 --slo-weight 0.05
    * python scripts/train_qlearning.py data/processed/code.parquet --seed 1 --slo-weight 0.5 --episodes 20

Notes:
    * --days are 0-based indices; the default 0 1 2 3 is the training split
    * <name> is qlearning_lam<slo-weight>_seed<seed>
"""
import argparse
import dataclasses
import json
from pathlib import Path
import pandas as pd
from agents.qlearning import QLearningAgent
from autoscaler.config import EnvConfig, QLearningConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.trace import load_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slo-weight", type=float, default=None, help="lambda, the reward weight on SLO violations")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--days", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--out-dir", default="results/qlearning")
    args = parser.parse_args()

    trace = load_trace(args.trace)
    cfg = EnvConfig()
    if args.slo_weight is not None:
        cfg.reward.slo_weight = args.slo_weight
    ql = QLearningConfig()
    if args.episodes is not None:
        ql.episodes = args.episodes

    starts = trace.day_starts()
    env = AutoscalerEnv(trace, cfg, day_starts=[starts[d] for d in args.days])
    agent = QLearningAgent(cfg.sim, ql)

    def log(episode, total, eps):
        if episode % 10 == 0 or episode == ql.episodes - 1:
            print(f"episode {episode:4d}  return {total:12.1f}  epsilon {eps:.3f}", flush=True)

    returns = agent.train(env, seed=args.seed, on_episode=log)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"qlearning_lam{cfg.reward.slo_weight:g}_seed{args.seed}"
    agent.save(out / name)
    pd.DataFrame({
        "episode": range(len(returns)),
        "return": returns,
        "epsilon": [agent.epsilon(e, len(returns)) for e in range(len(returns))],
    }).to_csv(out / f"{name}_curve.csv", index=False)
    run_config = {"args": vars(args), "env": dataclasses.asdict(cfg), "qlearning": dataclasses.asdict(ql)}
    (out / f"{name}_config.json").write_text(json.dumps(run_config, indent=2))
    visited = int((agent.visits.sum(axis=1) > 0).sum())
    print(f"\nvisited {visited} of {agent.n_states} states -> {out / name}_*")


if __name__ == "__main__":
    main()
