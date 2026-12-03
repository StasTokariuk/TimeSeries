import os
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed
from sb3_contrib import MaskablePPO

from cvrp_environment import CvrpEnv, InstanceGenerator
from baselines import exact_optimum

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "tb_logs")
MODEL_DIR = os.path.join(BASE_DIR, "models")
N_ENVS = 16
VALIDATION_SIZE = 100
VALIDATION_SEED = 1000

DEFAULTS = {"action_mode": "ranked", "masked": True, "lr": 5e-4, "steps": 500_000, "seed": 1}

EXPERIMENTS = {
    "A_PPO_nomask": {"action_mode": "index", "masked": False},
    "B_MaskablePPO_index": {"action_mode": "index"},
    "C_MaskablePPO_ranked": {},
    "D_ranked_lr_3e-3": {"lr": 3e-3},
    "E_ranked_lr_5e-5": {"lr": 5e-5},
    "F_MaskablePPO_ranked_long": {"steps": 2_000_000},
    "C2_ranked_seed2": {"seed": 2},
    "C3_ranked_seed3": {"seed": 3},
}


def experiment_config(name: str) -> dict:
    return {**DEFAULTS, **EXPERIMENTS[name]}


def policy_actions(model, observations, masks, masked, deterministic=True):
    if masked:
        actions, _ = model.predict(observations, action_masks=masks, deterministic=deterministic)
    else:
        actions, _ = model.predict(observations, deterministic=deterministic)
    return actions


def solve_batch(model, instances: list, action_mode: str, masked: bool, deterministic: bool = True) -> list:
    envs = [CvrpEnv(InstanceGenerator(len(x["demands"]) - 1), action_mode, masked) for x in instances]
    obs = np.stack([env.reset(options={"instance": x})[0] for env, x in zip(envs, instances)])
    results = [None] * len(envs)
    active = list(range(len(envs)))
    while active:
        masks = np.stack([envs[i].action_masks() for i in active])
        actions = policy_actions(model, obs[active], masks, masked, deterministic)
        remaining = []
        for i, action in zip(active, actions):
            obs[i], _, terminated, truncated, info = envs[i].step(action)
            if terminated or truncated:
                results[i] = info
            else:
                remaining.append(i)
        active = remaining
    return results


class RoutingMonitor(BaseCallback):
    def __init__(self, instances, optimum, action_mode, masked, every: int = 20_000):
        super().__init__()
        self.instances, self.optimum = instances, optimum
        self.action_mode, self.masked, self.every = action_mode, masked, every
        self.next_eval = 0
        self.episodes = []

    def _on_step(self) -> bool:
        self.episodes += [i for i, done in zip(self.locals["infos"], self.locals["dones"]) if done]
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self._evaluate()
        return True

    def _on_rollout_end(self):
        if self.episodes:
            self.logger.record("routing/route_length", np.mean([e["length"] for e in self.episodes]))
            self.logger.record("routing/solved_share", np.mean([e["solved"] for e in self.episodes]))
            self.logger.record("routing/invalid_actions", np.mean([e["invalid_share"] for e in self.episodes]))
            self.episodes = []

    def _evaluate(self):
        results = solve_batch(self.model, self.instances, self.action_mode, self.masked)
        solved = np.array([r["solved"] for r in results])
        self.logger.record("validation/solved_share", solved.mean())
        if solved.any():
            lengths = np.array([r["length"] for r in results])
            gap = np.mean(lengths[solved] / self.optimum[solved] - 1.0) * 100.0
            self.logger.record("validation/gap_percent", gap)
        self.logger.dump(self.num_timesteps)


def validation_set():
    instances = InstanceGenerator().dataset(VALIDATION_SIZE, VALIDATION_SEED)
    optimum = np.array([exact_optimum(x)[1] for x in instances])
    return instances, optimum


def train(name: str, instances: list, optimum: np.ndarray):
    config = experiment_config(name)
    algorithm = MaskablePPO if config["masked"] else PPO
    path = os.path.join(MODEL_DIR, name)
    if os.path.exists(path + ".zip"):
        print(f"[INFO] {name:<32} | завантажено збережену модель")
        return algorithm.load(path, device="cpu")

    set_random_seed(config["seed"])
    torch.set_num_threads(4)
    env = make_vec_env(
        CvrpEnv, n_envs=N_ENVS, seed=config["seed"],
        env_kwargs={"action_mode": config["action_mode"], "masked": config["masked"]},
    )
    start_lr = config["lr"]
    model = algorithm(
        "MlpPolicy", env,
        learning_rate=lambda progress: start_lr * (0.1 + 0.9 * progress),
        n_steps=256, batch_size=512, n_epochs=8,
        gamma=1.0, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
        policy_kwargs={"net_arch": [256, 256], "activation_fn": torch.nn.Tanh},
        tensorboard_log=LOG_DIR, seed=config["seed"], device="cpu", verbose=0,
    )
    monitor = RoutingMonitor(instances, optimum, config["action_mode"], config["masked"])
    started = time.perf_counter()
    model.learn(total_timesteps=config["steps"], callback=monitor, tb_log_name=name)
    print(f"[INFO] {name:<32} | кроків: {model.num_timesteps} | час: {time.perf_counter() - started:.0f} с")
    model.save(path)
    return model
