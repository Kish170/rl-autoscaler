"""PPO agent (stable-baselines3) on the continuous observation

Pieces:
    * make_vec_env: parallel training envs, each loading the trace itself and drawing episodes from the given days
    * make_model: MlpPolicy PPO with the settings in PPOConfig
    * PPOAgent: a trained model plus its frozen VecNormalize stats, behind the same reset() / act(obs) interface as the Q-learning agent

Notes:
    * The env returns raw observations; VecNormalize scales observations and rewards during training
    * A model is only usable with the VecNormalize stats it was trained with, so the two are always saved and loaded together
    * Workers load the trace from its path instead of receiving it pickled from the parent, which would copy it once per worker
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
from autoscaler.config import EnvConfig, PPOConfig
from autoscaler.env import AutoscalerEnv
from autoscaler.trace import load_trace


def make_env_fn(trace_path: str, cfg: EnvConfig, days: list[int], seed: int):
    def init():
        trace = load_trace(trace_path)
        starts = trace.day_starts()
        env = AutoscalerEnv(trace, cfg, day_starts=[starts[d] for d in days])
        env.reset(seed=seed)
        return env
    return init


def make_vec_env(trace_path: str, cfg: EnvConfig, days: list[int], n_envs: int, seed: int,
                 gamma: float, subprocess: bool = True, monitor_path: str | None = None) -> VecNormalize:
    """n_envs envs on the given days, wrapped in VecNormalize for training

    monitor_path, if given, receives every episode's raw (unnormalized) return as CSV
    """
    fns = [make_env_fn(trace_path, cfg, days, seed + i) for i in range(n_envs)]
    venv = VecMonitor(SubprocVecEnv(fns) if subprocess else DummyVecEnv(fns), filename=monitor_path)
    return VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=gamma)


def make_model(venv: VecNormalize, ppo: PPOConfig, seed: int) -> PPO:
    return PPO("MlpPolicy", venv, gamma=ppo.gamma, learning_rate=ppo.learning_rate, n_steps=ppo.n_steps,
               batch_size=ppo.batch_size, n_epochs=ppo.n_epochs, seed=seed, verbose=0)


def save(model: PPO, venv: VecNormalize, path_stem):
    """Write <path_stem>.zip (the model) and <path_stem>_vecnormalize.pkl (its observation stats)"""
    model.save(f"{path_stem}.zip")
    venv.save(f"{path_stem}_vecnormalize.pkl")


class PPOAgent:
    def __init__(self, model: PPO, vecnorm: VecNormalize):
        self.model = model
        self.vecnorm = vecnorm

    @classmethod
    def load(cls, path_stem, env: AutoscalerEnv) -> "PPOAgent":
        """Load a model and its stats for evaluation on env (used only for its observation and action spaces)"""
        vecnorm = VecNormalize.load(f"{path_stem}_vecnormalize.pkl", DummyVecEnv([lambda: env]))
        # evaluation must not update the running stats, and rewards are reported unscaled
        vecnorm.training = False
        vecnorm.norm_reward = False
        model = PPO.load(f"{path_stem}.zip", device="cpu")
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(f"model expects observations of shape {model.observation_space.shape}, "
                             f"env gives {env.observation_space.shape}")
        return cls(model, vecnorm)

    def reset(self):
        pass

    def act(self, obs) -> int:
        """Deterministic action index (0 remove, 1 hold, 2 add) for a raw observation"""
        scaled = self.vecnorm.normalize_obs(np.asarray(obs, dtype=np.float32)[None])
        action, _ = self.model.predict(scaled, deterministic=True)
        return int(action[0])
