import glob
import itertools
import os
import time
import numpy as np
import pandas as pd
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from cvrp_environment import CvrpEnv, InstanceGenerator, distance_matrix
from baselines import (
    route_length, check_solution, random_policy, nearest_neighbour, clarke_wright, exact_optimum,
)
from training import LOG_DIR, solve_batch, experiment_config

TEST_SIZE = 200
TEST_SEED = 5000
SAMPLES = 64
OPTIMUM = "Точний оптимум (DP)"


def verify_exact_solver(trials: int = 20, n: int = 6) -> float:
    # Повний перебір перестановок з усіма розрізами на рейси
    worst = 0.0
    generator = InstanceGenerator(n_customers=n, capacity=15)
    for instance in generator.dataset(trials, 77):
        dist = distance_matrix(instance["coords"])
        best = np.inf
        for order in itertools.permutations(range(1, n + 1)):
            cost = [0.0] + [np.inf] * n
            for i in range(n):
                load, inner = 0, 0.0
                for j in range(i, n):
                    load += instance["demands"][order[j]]
                    if load > instance["capacity"]:
                        break
                    if j > i:
                        inner += dist[order[j - 1], order[j]]
                    cost[j + 1] = min(cost[j + 1], cost[i] + dist[0, order[i]] + inner + dist[order[j], 0])
            best = min(best, cost[n])
        worst = max(worst, abs(best - exact_optimum(instance)[1]))
    return float(worst)


def sampled_solutions(model, instances: list, config: dict, samples: int = SAMPLES) -> list:
    torch.manual_seed(0)
    best = solve_batch(model, instances, config["action_mode"], config["masked"])
    repeated = [x for x in instances for _ in range(samples)]
    results = solve_batch(model, repeated, config["action_mode"], config["masked"], deterministic=False)
    for i in range(len(instances)):
        for candidate in results[i * samples:(i + 1) * samples]:
            if candidate["solved"] and (not best[i]["solved"] or candidate["length"] < best[i]["length"]):
                best[i] = candidate
    return best


def summarize(name: str, routes: list, solved: np.ndarray, instances: list, optimum: np.ndarray,
              seconds: float) -> dict:
    lengths = np.array([route_length(r, distance_matrix(x["coords"])) for r, x in zip(routes, instances)])
    valid = np.array([bool(s) and check_solution(r, x) for r, s, x in zip(routes, solved, instances)])
    gaps = (lengths[valid] / optimum[valid] - 1.0) * 100.0
    if valid.any() and gaps.min() < -1e-6:
        raise AssertionError(f"{name}: знайдено маршрут, коротший за точний оптимум")
    return {
        "Метод": name,
        "Розв'язано_%": float(valid.mean() * 100.0),
        "Довжина": float(lengths[valid].mean()) if valid.any() else np.nan,
        "Gap_%": float(gaps.mean()) if valid.any() else np.nan,
        "Gap_медіана_%": float(np.median(gaps)) if valid.any() else np.nan,
        "Оптимальних_%": float((gaps < 1e-6).sum() / len(instances) * 100.0),
        "Час_мс": float(seconds / len(instances) * 1000.0),
        "gaps": gaps,
    }


def evaluate_all(models: dict, best_name: str, instances: list) -> pd.DataFrame:
    started = time.perf_counter()
    exact = [exact_optimum(x) for x in instances]
    exact_time = time.perf_counter() - started
    optimum = np.array([v for _, v in exact])
    rows = []

    rng = np.random.default_rng(3)
    heuristics = {
        "Випадкова політика": lambda x: random_policy(x, rng),
        "Найближчий сусід": nearest_neighbour,
        "Clarke–Wright": clarke_wright,
    }
    for name, method in heuristics.items():
        started = time.perf_counter()
        routes = [method(x) for x in instances]
        rows.append(summarize(name, routes, np.ones(len(instances)), instances, optimum,
                              time.perf_counter() - started))

    for name, model in models.items():
        config = experiment_config(name)
        started = time.perf_counter()
        results = solve_batch(model, instances, config["action_mode"], config["masked"])
        rows.append(summarize(name, [r["route"] for r in results], np.array([r["solved"] for r in results]),
                              instances, optimum, time.perf_counter() - started))

    started = time.perf_counter()
    results = sampled_solutions(models[best_name], instances, experiment_config(best_name))
    rows.append(summarize(f"{best_name} + {SAMPLES} семплів", [r["route"] for r in results],
                          np.array([r["solved"] for r in results]), instances, optimum,
                          time.perf_counter() - started))

    rows.append(summarize(OPTIMUM, [r for r, _ in exact], np.ones(len(instances)), instances, optimum, exact_time))
    return pd.DataFrame(rows)


def robustness_test(model, name: str, capacities=(18, 24, 30, 40), size: int = 100) -> pd.DataFrame:
    config = experiment_config(name)
    rows = []
    for capacity in capacities:
        instances = InstanceGenerator(capacity=capacity).dataset(size, 9000)
        optimum = np.array([exact_optimum(x)[1] for x in instances])
        results = solve_batch(model, instances, config["action_mode"], config["masked"])
        rl = np.array([r["length"] for r in results])
        nn = np.array([route_length(nearest_neighbour(x), distance_matrix(x["coords"])) for x in instances])
        cw = np.array([route_length(clarke_wright(x), distance_matrix(x["coords"])) for x in instances])
        solved = np.array([r["solved"] for r in results])
        rows.append({
            "Вантажність": capacity,
            "Розв'язано_%": solved.mean() * 100.0,
            "Gap_RL_%": np.mean(rl[solved] / optimum[solved] - 1.0) * 100.0,
            "Gap_NN_%": np.mean(nn / optimum - 1.0) * 100.0,
            "Gap_CW_%": np.mean(cw / optimum - 1.0) * 100.0,
        })
    return pd.DataFrame(rows)


def read_tensorboard(name: str) -> dict:
    folders = sorted(glob.glob(os.path.join(LOG_DIR, f"{name}_[0-9]*")), key=os.path.getmtime)
    if not folders:
        raise FileNotFoundError(f"Немає логів TensorBoard для {name}")
    events = EventAccumulator(folders[-1], size_guidance={"scalars": 0})
    events.Reload()
    return {
        tag: (np.array([e.step for e in events.Scalars(tag)]), np.array([e.value for e in events.Scalars(tag)]))
        for tag in events.Tags()["scalars"]
    }


def policy_trace(model, instance: dict, config: dict) -> tuple:
    env = CvrpEnv(action_mode=config["action_mode"], masked=config["masked"])
    obs, _ = env.reset(options={"instance": instance})
    matrix, done = [], False
    while not done:
        tensor, _ = model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            if config["masked"]:
                distribution = model.policy.get_distribution(tensor, action_masks=env.action_masks())
            else:
                distribution = model.policy.get_distribution(tensor)
        probs = distribution.distribution.probs[0].numpy()
        by_node = np.zeros(env.n + 1)
        for action, p in enumerate(probs):
            by_node[env._action_to_node(action)] += p
        matrix.append(by_node)
        obs, _, terminated, truncated, info = env.step(int(np.argmax(probs)))
        done = terminated or truncated
    return np.array(matrix).T, info
