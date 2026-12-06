"""Train the PPO agent on training days of a trace, evaluating on the validation day as it goes

Every --eval-every steps the current policy runs one deterministic episode on --eval-day; the best one so far is kept.
Writes to --out-dir:
    * <name>.zip and <name>_vecnormalize.pkl: the final model and its observation stats
    * <name>_best.zip and <name>_best_vecnormalize.pkl: the checkpoint with the best validation-day return
    * <name>_eval.csv: validation-day return per evaluation (the learning curve)
    * <name>_train.monitor.csv: raw return of every training episode
    * <name>_config.json: every setting the run used

Usage:
    * python scripts/train_ppo.py data/processed/code.parquet --seed 0 --slo-weight 0.05
    * python scripts/train_ppo.py data/processed/code.parquet --seed 0 --timesteps 1000000 --learning-rate 1e-4

Notes:
    * --days are 0-based indices; the default 0 1 2 3 is the training split and day 4 the validation day
    * <name> is ppo_lam<slo-weight>_seed<seed>
"""
import argparse
import dataclasses
import json
from pathlib import Path
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from agents.ppo import make_model, make_vec_env, save
from autoscaler.config import EnvConfig, PPOConfig


class SaveWithStats(BaseCallback):
    """Saves the model together with its VecNormalize stats; used when a new best evaluation comes in"""

    def __init__(self, path_stem: Path):
        super().__init__()
        self.path_stem = path_stem

    def _on_step(self) -> bool:
        save(self.model, self.model.get_env(), self.path_stem)
        return True


class RecordEvals(BaseCallback):
    """Collects (timesteps, validation return) after every evaluation"""

    def __init__(self):
        super().__init__()
        self.rows: list[dict] = []

    def _on_step(self) -> bool:
        self.rows.append({"timesteps": self.num_timesteps, "eval_return": self.parent.last_mean_reward})
        return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slo-weight", type=float, default=None, help="lambda, the reward weight on SLO violations")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--days", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--eval-day", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=25_000, help="training steps between validation-day evaluations")
    parser.add_argument("--out-dir", default="results/ppo")
    args = parser.parse_args()

    cfg = EnvConfig()
    if args.slo_weight is not None:
        cfg.reward.slo_weight = args.slo_weight
    ppo = PPOConfig()
    for field in ("timesteps", "n_envs", "n_steps", "learning_rate"):
        value = getattr(args, field)
        if value is not None:
            setattr(ppo, "total_timesteps" if field == "timesteps" else field, value)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    name = f"ppo_lam{cfg.reward.slo_weight:g}_seed{args.seed}"

    venv = make_vec_env(args.trace, cfg, args.days, ppo.n_envs, args.seed, ppo.gamma,
                        monitor_path=str(out / f"{name}_train"))
    eval_env = make_vec_env(args.trace, cfg, [args.eval_day], 1, args.seed + 1000, ppo.gamma, subprocess=False)
    # validation returns are reported unscaled, and the eval env's stats are copied from training, never learned
    eval_env.training = False
    eval_env.norm_reward = False
    record = RecordEvals()
    eval_cb = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=max(args.eval_every // ppo.n_envs, 1),
                           deterministic=True, callback_on_new_best=SaveWithStats(out / f"{name}_best"),
                           callback_after_eval=record, verbose=1)

    model = make_model(venv, ppo, args.seed)
    model.learn(ppo.total_timesteps, callback=eval_cb)
    save(model, venv, out / name)

    pd.DataFrame(record.rows, columns=["timesteps", "eval_return"]).to_csv(out / f"{name}_eval.csv", index=False)
    run_config = {"args": vars(args), "env": dataclasses.asdict(cfg), "ppo": dataclasses.asdict(ppo)}
    (out / f"{name}_config.json").write_text(json.dumps(run_config, indent=2))
    print(f"\nbest validation return {eval_cb.best_mean_reward:.1f} -> {out / name}_*")
    venv.close()
    eval_env.close()


if __name__ == "__main__":
    main()
