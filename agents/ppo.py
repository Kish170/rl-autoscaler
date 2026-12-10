"""PPO agent (stable-baselines3) on the full raw observation

    * Trains a small actor-critic network on the training days, with observations and rewards normalized
    * Checks itself on the validation day as it trains and keeps the best checkpoint
    * PPOAgent wraps a trained model and its frozen normalization statistics behind the same reset() / act(obs)
      interface as the Q-learning agent
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
from autoscaler.config import TRAIN_DAYS, VALIDATION_DAY, EnvConfig, calibrated
from autoscaler.env import AutoscalerEnv
from autoscaler.trace import load_trace

# about 12 checks over a 300k-step run: often enough to catch the best checkpoint, rare enough to cost little
EVAL_EVERY_STEPS = 25_000


@dataclass
class PPOConfig:
    """PPO settings; learning_rate and n_steps come from scripts/tune_ppo.py once it has run

    Each update collects n_steps from each of n_envs workers, so one rollout is n_steps * n_envs decisions
    """
    gamma: float = 0.99
    learning_rate: float = calibrated("ppo", "learning_rate", 3e-4)
    n_steps: int = calibrated("ppo", "n_steps", 512)
    batch_size: int = 256
    n_epochs: int = 10
    n_envs: int = 8
    total_timesteps: int = 300_000


def make_env_fn(trace_path: str, cfg: EnvConfig, days: list[int]):
    # each worker loads the trace from its path, rather than receiving a pickled copy from the parent
    def init():
        trace = load_trace(trace_path)
        starts = trace.day_starts()
        return AutoscalerEnv(trace, cfg, day_starts=[starts[d] for d in days])
    return init


def make_vec_env(trace_path: str, cfg: EnvConfig, days: list[int], n_envs: int, gamma: float,
                 subprocess: bool = True, monitor_path: str | None = None) -> VecNormalize:
    """n_envs envs whose episodes start on the given days, normalized for training

    monitor_path, if given, receives every episode's raw (unnormalized) return as CSV
    """
    fns = [make_env_fn(trace_path, cfg, days) for _ in range(n_envs)]
    venv = VecMonitor(SubprocVecEnv(fns) if subprocess else DummyVecEnv(fns), filename=monitor_path)
    return VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=gamma)


def make_model(venv: VecNormalize, ppo: PPOConfig, seed: int) -> PPO:
    """An untrained MlpPolicy PPO with these settings"""
    return PPO("MlpPolicy", venv, gamma=ppo.gamma, learning_rate=ppo.learning_rate, n_steps=ppo.n_steps,
               batch_size=ppo.batch_size, n_epochs=ppo.n_epochs, seed=seed, device="cpu", verbose=0)


def save(model: PPO, venv: VecNormalize, path_stem: Path | str):
    """Write <path_stem>.zip (the model) and <path_stem>_vecnormalize.pkl (its observation stats)"""
    model.save(f"{path_stem}.zip")
    venv.save(f"{path_stem}_vecnormalize.pkl")


class SaveWithStats(BaseCallback):
    """Saves the model with the training env's normalization stats whenever a new best evaluation comes in"""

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


def train(trace_path: str, cfg: EnvConfig, ppo: PPOConfig, seed: int, path_stem: Path) -> tuple[float, list[dict]]:
    """Train on the training days, checking the validation day every EVAL_EVERY_STEPS steps

    Writes <path_stem>_best.* (the best validation checkpoint), <path_stem>.* (the final model) and
    <path_stem>_train.monitor.csv; returns the best validation return and the learning curve
    """
    if ppo.total_timesteps < EVAL_EVERY_STEPS:
        raise ValueError(f"{ppo.total_timesteps} steps is fewer than one validation check every {EVAL_EVERY_STEPS}")
    venv = make_vec_env(trace_path, cfg, list(TRAIN_DAYS), ppo.n_envs, ppo.gamma, monitor_path=f"{path_stem}_train")
    eval_env = make_vec_env(trace_path, cfg, [VALIDATION_DAY], 1, ppo.gamma, subprocess=False)
    # validation returns are reported unscaled; the library copies the training stats in before each evaluation
    eval_env.training = False
    eval_env.norm_reward = False
    record = RecordEvals()
    eval_cb = EvalCallback(eval_env, n_eval_episodes=1, eval_freq=max(EVAL_EVERY_STEPS // ppo.n_envs, 1),
                           deterministic=True, callback_on_new_best=SaveWithStats(Path(f"{path_stem}_best")),
                           callback_after_eval=record, verbose=0)
    try:
        model = make_model(venv, ppo, seed)
        model.learn(ppo.total_timesteps, callback=eval_cb)
        save(model, venv, path_stem)
    finally:
        venv.close()
        eval_env.close()
    return float(eval_cb.best_mean_reward), record.rows


class PPOAgent:
    """A trained PPO model and its frozen normalization stats, acting deterministically"""

    def __init__(self, model: PPO, vecnorm: VecNormalize):
        self.model = model
        self.vecnorm = vecnorm

    @classmethod
    def load(cls, path_stem, env: AutoscalerEnv) -> "PPOAgent":
        """Load a model and its stats for evaluation on env (used only for its observation and action spaces)"""
        model = PPO.load(f"{path_stem}.zip", device="cpu")
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(f"model expects observations of shape {model.observation_space.shape}, "
                             f"env gives {env.observation_space.shape} (trained before an observation change?)")
        vecnorm = VecNormalize.load(f"{path_stem}_vecnormalize.pkl", DummyVecEnv([lambda: env]))
        # evaluation must not update the running stats, and rewards are reported unscaled
        vecnorm.training = False
        vecnorm.norm_reward = False
        return cls(model, vecnorm)

    def reset(self):
        """Nothing to clear between days; present so every policy shares the same interface"""

    def act(self, obs) -> int:
        """Deterministic action index (0 remove, 1 hold, 2 add) for a raw observation"""
        scaled = self.vecnorm.normalize_obs(np.asarray(obs, dtype=np.float32)[None])
        action, _ = self.model.predict(scaled, deterministic=True)
        return int(action[0])
