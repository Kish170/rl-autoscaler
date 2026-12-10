"""Tune the tabular Q-learning agent: grid search over its discount, learning rate and training length

    * Every setting trains on the training days of the code trace with two seeds, at one SLO weight
    * Each trained agent then runs the validation day greedily and is scored by its own return
    * The setting with the best mean validation return over seeds wins, as checkpoints are chosen for PPO
    * The grid is far smaller than the tuned HPA's, so tuning cannot be what separates them

Usage:
    * python scripts/tune_qlearning.py

Notes:
    * Writes the "qlearning" section of autoscaler/calibration.json, which QLearningConfig reads
    * Per-run results go to results/qlearning_tuning.csv
    * Settles the settings once at one SLO weight; the other weights train with the same settings
"""
import dataclasses
from pathlib import Path
import time
import pandas as pd
from agents.qlearning import QLearningAgent, QLearningConfig
from autoscaler import calibration
from autoscaler.config import VALIDATION_DAY, EnvConfig, calibrated
from autoscaler.env import AutoscalerEnv
from autoscaler.fixed_fleet import calibration_stamp, code_hash, run_in_parallel, trace_path
from autoscaler.trace import DAY_S, Trace
from autoscaler.tuning import pick_best_validation_return

REPO = Path(__file__).resolve().parents[1]
GAMMAS = (0.97, 0.99)
ALPHAS = (0.1, 0.2)
EPISODES = (300, 500)
SEEDS = (0, 1)
TUNING_SLO_WEIGHT = 0.1
SETTING_COLUMNS = ["gamma", "alpha", "episodes"]
REPORTED = ["slo_violation_rate", "worst_hour_violation_rate", "replica_minutes", "churn"]


def one_setting(trace: Trace, gamma: float, alpha: float, episodes: int, seed: int) -> dict:
    """Train one agent with these settings on the training days, then score it greedily on the validation day"""
    cfg = EnvConfig()
    cfg.reward = dataclasses.replace(cfg.reward, slo_weight=TUNING_SLO_WEIGHT)
    agent = QLearningAgent(cfg.sim, QLearningConfig(gamma=gamma, alpha=alpha, episodes=episodes))
    returns = agent.train(AutoscalerEnv(trace, cfg), seed=seed)

    env = AutoscalerEnv(trace, cfg)
    obs, _ = env.reset(options={"start_s": VALIDATION_DAY * DAY_S})
    total_reward, done = 0.0, False
    while not done:
        obs, reward, terminated, truncated, info = env.step(agent.act(obs))
        total_reward, done = total_reward + reward, terminated or truncated
    visited = (agent.visits.sum(axis=1) > 0).mean()
    return {"gamma": gamma, "alpha": alpha, "episodes": episodes, "seed": seed, "return": total_reward,
            **{key: info["episode_metrics"][key] for key in REPORTED},
            "states_visited": float(visited), "train_return_last_50": float(pd.Series(returns).tail(50).mean())}


def main():
    if TUNING_SLO_WEIGHT not in calibrated("reward", "slo_weights", []):
        raise SystemExit(f"SLO weight {TUNING_SLO_WEIGHT} is not a calibrated weight; run scripts/sweep_lambda.py first")
    # longest runs first, so the workers finish close together
    jobs = [(gamma, alpha, episodes, seed) for episodes in sorted(EPISODES, reverse=True)
            for gamma in GAMMAS for alpha in ALPHAS for seed in SEEDS]
    started = time.time()
    runs = pd.DataFrame(run_in_parallel(one_setting, jobs, trace_path("code")))
    print(f"{len(jobs)} Q-learning runs trained and scored in {(time.time() - started) / 60:.0f} min")
    out = REPO / "results" / "qlearning_tuning.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out, index=False)

    by_setting = runs.groupby(SETTING_COLUMNS)
    table = pd.DataFrame({
        "val_return": by_setting["return"].mean(),
        "val_return_worst_seed": by_setting["return"].min(),
        "val_viol_%": 100 * by_setting.slo_violation_rate.mean(),
        "val_worst_hour_%": 100 * by_setting.worst_hour_violation_rate.mean(),
        "val_replica_min": by_setting.replica_minutes.mean(),
        "val_churn": by_setting.churn.mean(),
        "states_visited_%": 100 * by_setting.states_visited.mean(),
    })
    pd.set_option("display.width", 200)
    print(table.round(1).to_string())

    gamma, alpha, episodes = pick_best_validation_return(runs, SETTING_COLUMNS)
    print(f"chosen: gamma {gamma:g}, alpha {alpha:g}, {episodes} episodes "
          f"(mean validation return {table.loc[(gamma, alpha, episodes), 'val_return']:.0f})")
    if episodes == max(EPISODES):
        print("note: the longest training won; more episodes might still help")

    sim = EnvConfig().sim
    calibration.update("qlearning", {
        "gamma": float(gamma), "alpha": float(alpha), "episodes": int(episodes),
        "slo_weight": TUNING_SLO_WEIGHT, "seeds": list(SEEDS), "validation_day": VALIDATION_DAY,
        "gammas_searched": list(GAMMAS), "alphas_searched": list(ALPHAS), "episodes_searched": list(EPISODES),
        "stamp": {**calibration_stamp(sim), "agent_code_hash": code_hash((REPO / "agents" / "qlearning.py",))},
    })
    print(f"wrote qlearning section to {calibration.PATH.name}")


if __name__ == "__main__":
    main()
