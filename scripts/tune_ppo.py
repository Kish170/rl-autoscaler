"""Tune the PPO agent: grid search over its learning rate and rollout length

    * Every setting trains on the training days of the code trace with two seeds, at one SLO weight
    * Each run keeps its best validation-day checkpoint; the setting with the best mean of those returns wins

Usage:
    * python scripts/tune_ppo.py

Notes:
    * Writes the "ppo" section of autoscaler/calibration.json, which PPOConfig reads
    * Per-run results go to results/ppo_tuning.csv (rewritten after every run, so a crash keeps finished runs) and
      the trained runs to results/ppo_tuning/
    * Runs one at a time, since each run uses parallel workers of its own
"""
import dataclasses
from pathlib import Path
import time
import pandas as pd
from agents.ppo import PPOConfig, train
from autoscaler import calibration
from autoscaler.config import VALIDATION_DAY, EnvConfig, calibrated
from autoscaler.fixed_fleet import calibration_stamp, code_hash, trace_path
from autoscaler.tuning import pick_best_validation_return

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "ppo_tuning"
LEARNING_RATES = (1e-4, 3e-4)
N_STEPS = (512, 2048)
SEEDS = (0, 1)
TUNING_SLO_WEIGHT = 0.1
SETTING_COLUMNS = ["learning_rate", "n_steps"]


def main():
    if TUNING_SLO_WEIGHT not in calibrated("reward", "slo_weights", []):
        raise SystemExit(f"SLO weight {TUNING_SLO_WEIGHT} is not a calibrated weight; run scripts/sweep_lambda.py first")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig()
    cfg.reward = dataclasses.replace(cfg.reward, slo_weight=TUNING_SLO_WEIGHT)
    rows = []
    started = time.time()
    for learning_rate in LEARNING_RATES:
        for n_steps in N_STEPS:
            for seed in SEEDS:
                ppo = dataclasses.replace(PPOConfig(), learning_rate=learning_rate, n_steps=n_steps)
                stem = OUT_DIR / f"ppo_lr{learning_rate:g}_n{n_steps}_seed{seed}"
                best_return, _ = train(trace_path("code"), cfg, ppo, seed, stem)
                rows.append({"learning_rate": learning_rate, "n_steps": n_steps, "seed": seed, "return": best_return})
                pd.DataFrame(rows).to_csv(REPO / "results" / "ppo_tuning.csv", index=False)
                print(f"lr {learning_rate:g}, n_steps {n_steps}, seed {seed}: best validation return {best_return:.0f}",
                      flush=True)
    print(f"{len(rows)} PPO runs trained in {(time.time() - started) / 60:.0f} min")
    runs = pd.DataFrame(rows)

    by_setting = runs.groupby(SETTING_COLUMNS)["return"]
    print(pd.DataFrame({"val_return": by_setting.mean(), "val_return_worst_seed": by_setting.min()}).round(0).to_string())
    learning_rate, n_steps = pick_best_validation_return(runs, SETTING_COLUMNS)
    print(f"chosen: learning rate {learning_rate:g}, n_steps {n_steps}")

    calibration.update("ppo", {
        "learning_rate": float(learning_rate), "n_steps": int(n_steps),
        "slo_weight": TUNING_SLO_WEIGHT, "seeds": list(SEEDS), "validation_day": VALIDATION_DAY,
        "learning_rates_searched": list(LEARNING_RATES), "n_steps_searched": list(N_STEPS),
        "stamp": {**calibration_stamp(cfg.sim), "agent_code_hash": code_hash((REPO / "agents" / "ppo.py",))},
    })
    print(f"wrote ppo section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
