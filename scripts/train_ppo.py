"""Train the PPO agent on the training days of the code trace, keeping its best validation-day checkpoint

    * Trains every calibrated SLO weight for each seed, one run at a time, or only the SLO weight given
    * Each run uses parallel workers of its own, so runs go one after another

Usage:
    * python scripts/train_ppo.py
    * python scripts/train_ppo.py --slo-weight 0.1 --seeds 3 4

Notes:
    * Writes to results/ppo/, one set of files per run named ppo_lam<slo weight>_seed<seed>: the best checkpoint
      (_best.zip, _best_vecnormalize.pkl), the final model (.zip, _vecnormalize.pkl), the validation curve
      (_eval.csv), every training episode's return (_train.monitor.csv) and every setting used (_config.json)
"""
import argparse
import dataclasses
import json
from pathlib import Path
import pandas as pd
from agents.ppo import PPOConfig, train
from autoscaler.config import EnvConfig, calibrated
from autoscaler.fixed_fleet import trace_path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "ppo"
# 3 seeds per weight show the spread between training runs at a manageable training cost
SEEDS = (0, 1, 2)


def train_one(slo_weight: float, seed: int) -> str:
    """Train one agent, save it with its learning curve and settings, and return a one-line summary"""
    cfg = EnvConfig()
    cfg.reward = dataclasses.replace(cfg.reward, slo_weight=slo_weight)
    ppo = PPOConfig()
    name = f"ppo_lam{slo_weight:g}_seed{seed}"
    best_return, curve = train(trace_path("code"), cfg, ppo, seed, OUT_DIR / name)
    pd.DataFrame(curve, columns=["timesteps", "eval_return"]).to_csv(OUT_DIR / f"{name}_eval.csv", index=False)
    run_config = {"args": {"slo_weight": slo_weight, "seed": seed}, "env": dataclasses.asdict(cfg),
                  "ppo": dataclasses.asdict(ppo)}
    (OUT_DIR / f"{name}_config.json").write_text(json.dumps(run_config, indent=2))
    return f"{name}: best validation return {best_return:.0f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slo-weight", type=float, help="train only this SLO weight (default: every calibrated one)")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()

    weights = [args.slo_weight] if args.slo_weight is not None else calibrated("reward", "slo_weights", None)
    if weights is None:
        raise SystemExit("no calibrated SLO weights; run scripts/sweep_lambda.py first")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [(weight, seed) for weight in weights for seed in args.seeds]
    print(f"training {len(runs)} PPO runs ({PPOConfig().total_timesteps} steps each)")
    for weight, seed in runs:
        print(train_one(weight, seed), flush=True)
    print(f"written to {OUT_DIR}")


if __name__ == "__main__":
    main()
