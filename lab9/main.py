import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3.common.env_checker import check_env

from cvrp_environment import CvrpEnv, InstanceGenerator, distance_matrix, N_CUSTOMERS, CAPACITY
from baselines import route_length, nearest_neighbour, clarke_wright, exact_optimum
from training import EXPERIMENTS, experiment_config, validation_set, train, solve_batch
from evaluation import (
    TEST_SIZE, TEST_SEED, OPTIMUM, verify_exact_solver, evaluate_all, robustness_test,
    read_tensorboard, policy_trace,
)

plt.rcParams["figure.figsize"] = (16, 10)
plt.rcParams["font.size"] = 10
os.chdir(os.path.dirname(os.path.abspath(__file__)))

COLORS = {
    "A_PPO_nomask": "gray",
    "B_MaskablePPO_index": "steelblue",
    "C_MaskablePPO_ranked": "darkorange",
    "D_ranked_lr_3e-3": "seagreen",
    "E_ranked_lr_5e-5": "purple",
    "F_MaskablePPO_ranked_long": "crimson",
    "C2_ranked_seed2": "goldenrod",
    "C3_ranked_seed3": "saddlebrown",
}


def print_header(title: str):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_table(df: pd.DataFrame, digits: int = 3):
    print(df.to_string(index=False, float_format=lambda x: f"{x:.{digits}f}"))


def plot_curves(logs: dict, panels: list, title: str, filename: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    for ax, (names, tag, panel_title, ylabel, log_scale) in zip(axes.flat, panels):
        for name in names:
            if tag not in logs[name]:
                continue
            steps, values = logs[name][tag]
            ax.plot(steps / 1000, values, color=COLORS[name], linewidth=1.7, label=name)
        if log_scale:
            ax.set_yscale("log")
        ax.set_title(panel_title)
        ax.set_xlabel("Кроки середовища, тис.")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.show()


def draw_route(ax, instance: dict, route: list, title: str):
    coords, demands = instance["coords"], instance["demands"]
    palette = plt.cm.tab10.colors
    trip = 0
    for a, b in zip(route[:-1], route[1:]):
        ax.annotate("", xy=coords[b], xytext=coords[a],
                    arrowprops=dict(arrowstyle="->", lw=1.8, color=palette[trip % 10]))
        if b == 0:
            trip += 1
    ax.scatter(*coords[1:].T, s=260, color="white", edgecolor="black", zorder=3)
    ax.scatter(*coords[0], s=320, marker="s", color="black", zorder=3)
    for i in range(1, len(coords)):
        ax.text(*coords[i], str(i), ha="center", va="center", fontsize=9, zorder=4)
        ax.text(coords[i, 0], coords[i, 1] - 0.055, f"q={demands[i]}", ha="center", fontsize=8, color="dimgray")
    ax.set_title(title)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.1, 1.08)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)


def plot_solutions(model, name: str, instance: dict, filename: str):
    config = experiment_config(name)
    rl = solve_batch(model, [instance], config["action_mode"], config["masked"])[0]
    optimal_route, optimal_length = exact_optimum(instance)
    dist = distance_matrix(instance["coords"])
    solutions = [
        ("Найближчий сусід", nearest_neighbour(instance)),
        ("Clarke–Wright", clarke_wright(instance)),
        ("RL-агент (жадібно)", rl["route"]),
        ("Точний оптимум", optimal_route),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    fig.suptitle(f"Маршрути для тестового прикладу (клієнтів: {N_CUSTOMERS}, вантажність: {CAPACITY})",
                 fontsize=14, fontweight="bold")
    for ax, (title, route) in zip(axes.flat, solutions):
        length = route_length(route, dist)
        gap = round(max(length / optimal_length - 1, 0.0) * 100, 1)
        draw_route(ax, instance, route, f"{title}: довжина {length:.3f} (gap {gap:.1f} %)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(filename, dpi=130)
    plt.show()
    return {title: route for title, route in solutions}


def plot_policy_heatmap(model, name: str, instance: dict, filename: str):
    matrix, info = policy_trace(model, instance, experiment_config(name))
    fig, ax = plt.subplots(figsize=(16, 7))
    image = ax.imshow(matrix, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    chosen = info["route"][1:matrix.shape[1] + 1]
    ax.scatter(range(len(chosen)), chosen, marker="x", color="red", s=70, label="Обрана дія")
    ax.set_yticks(range(matrix.shape[0]), ["Депо"] + [str(i) for i in range(1, matrix.shape[0])])
    ax.set_xticks(range(matrix.shape[1]), range(1, matrix.shape[1] + 1))
    ax.set_xlabel("Крок побудови маршруту")
    ax.set_ylabel("Вузол")
    ax.set_title("Теплова карта політики: ймовірності вибору наступного вузла", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right")
    fig.colorbar(image, ax=ax)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_comparison(results: pd.DataFrame, robustness: pd.DataFrame, best_name: str, filename: str):
    fig, axes = plt.subplots(2, 2, figsize=(18, 11))
    fig.suptitle("Порівняння методів на тестових прикладах", fontsize=14, fontweight="bold")
    shown = results[results["Метод"] != OPTIMUM]
    colors = [COLORS.get(m, "crimson" if "семплів" in m else "lightslategray") for m in shown["Метод"]]

    axes[0, 0].barh(shown["Метод"], shown["Gap_%"], color=colors, edgecolor="black")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("1. Середнє відхилення від оптимуму, % (менше — краще)")
    for i, v in enumerate(shown["Gap_%"]):
        axes[0, 0].text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=9)

    axes[0, 1].barh(shown["Метод"], shown["Розв'язано_%"], color=colors, edgecolor="black")
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_title("2. Частка прикладів із повним допустимим розв'язком, %")

    names = ["Найближчий сусід", "Clarke–Wright", best_name, f"{best_name} + 64 семплів"]
    data = [results.loc[results["Метод"] == n, "gaps"].iloc[0] for n in names]
    axes[1, 0].boxplot(data, tick_labels=["Найближчий сусід", "Clarke–Wright", "RL жадібно", "RL + 64 семпли"],
                       showmeans=True)
    axes[1, 0].set_title("3. Розподіл відхилення від оптимуму, %")
    axes[1, 0].grid(True, axis="y", alpha=0.3)

    x = np.arange(len(robustness))
    for shift, column, label, color in ((-0.25, "Gap_NN_%", "Найближчий сусід", "lightslategray"),
                                        (0.0, "Gap_CW_%", "Clarke–Wright", "steelblue"),
                                        (0.25, "Gap_RL_%", "RL жадібно", "crimson")):
        axes[1, 1].bar(x + shift, robustness[column], 0.25, label=label, color=color, edgecolor="black")
    axes[1, 1].set_xticks(x, robustness["Вантажність"])
    axes[1, 1].set_xlabel("Вантажність транспортного засобу (навчання при 24)")
    axes[1, 1].set_ylabel("Gap, %")
    axes[1, 1].set_title("4. Стійкість до зміни конфігурації середовища")
    axes[1, 1].legend()
    axes[1, 1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=140)
    plt.show()


def main():
    instances, optimum = validation_set()

    if len(sys.argv) > 2 and sys.argv[1] == "--train":
        for name in sys.argv[2:]:
            train(name, instances, optimum)
        return

    print_header("1. ВЕРИФІКАЦІЯ СЕРЕДОВИЩА ТА ТОЧНОГО РОЗВ'ЯЗУВАЧА")
    check_env(CvrpEnv(), warn=True)
    print("Перевірка check_env (стандарт Gymnasium)  : ПРОЙДЕНО")
    print(f"Макс. розбіжність DP і повного перебору   : {verify_exact_solver():.2e}")
    env = CvrpEnv()
    print(f"Простір станів                            : {env.observation_space.shape}")
    print(f"Простір дій                               : Discrete({env.action_space.n})")

    print_header("2. НАВЧАННЯ АГЕНТІВ (логи TensorBoard у tb_logs)")
    models = {name: train(name, instances, optimum) for name in EXPERIMENTS}
    logs = {name: read_tensorboard(name) for name in EXPERIMENTS}

    summary = []
    for name in EXPERIMENTS:
        config = experiment_config(name)
        _, reward = logs[name]["rollout/ep_rew_mean"]
        _, gap = logs[name].get("validation/gap_percent", (np.array([]), np.array([])))
        final = solve_batch(models[name], instances, config["action_mode"], config["masked"])
        solved = np.array([r["solved"] for r in final])
        lengths = np.array([r["length"] for r in final])
        summary.append({
            "Експеримент": name,
            "lr": f"{config['lr']:.0e}",
            "Кроків_тис": config["steps"] // 1000,
            "Reward_старт": reward[0],
            "Reward_кінець": reward[-10:].mean(),
            "Val_solved_%": solved.mean() * 100,
            "Val_gap_%": np.mean(lengths[solved] / optimum[solved] - 1.0) * 100,
            "Нестабільність": np.std(gap[-8:]) if len(gap) >= 8 else np.nan,
        })
    summary = pd.DataFrame(summary)
    print_table(summary)

    valid = summary[summary["Val_solved_%"] >= 99.0]
    best_name = valid.loc[valid["Val_gap_%"].idxmin(), "Експеримент"]
    print(f"Найкраща політика за валідаційною вибіркою: {best_name}")

    first = ["A_PPO_nomask", "B_MaskablePPO_index", "C_MaskablePPO_ranked"]
    plot_curves(logs, [
        (first, "rollout/ep_rew_mean", "1. Середня винагорода за епізод", "Reward", False),
        (first, "validation/gap_percent", "2. Відхилення від оптимуму (валідація)", "Gap, %", True),
        (first, "validation/solved_share", "3. Частка повністю розв'язаних прикладів", "Частка", False),
        (first, "routing/invalid_actions", "4. Частка недопустимих дій під час навчання", "Частка", False),
    ], "Вплив маскування дій та структури простору дій", "fig1_masking_and_actions.png")

    rates = ["C_MaskablePPO_ranked", "D_ranked_lr_3e-3", "E_ranked_lr_5e-5"]
    seeds = ["C_MaskablePPO_ranked", "C2_ranked_seed2", "C3_ranked_seed3"]
    plot_curves(logs, [
        (rates, "rollout/ep_rew_mean", "1. Вплив learning rate: винагорода", "Reward", False),
        (rates, "validation/gap_percent", "2. Вплив learning rate: gap на валідації", "Gap, %", True),
        (seeds, "validation/gap_percent", "3. Стабільність: три значення seed", "Gap, %", True),
        (["C_MaskablePPO_ranked", "F_MaskablePPO_ranked_long"], "validation/gap_percent",
         "4. Вплив тривалості навчання", "Gap, %", True),
    ], "Параметри алгоритму та стабільність навчання", "fig2_hyperparameters.png")

    print_header(f"3. ТЕСТУВАННЯ НА {TEST_SIZE} НОВИХ ПРИКЛАДАХ")
    test_instances = InstanceGenerator().dataset(TEST_SIZE, TEST_SEED)
    results = evaluate_all(models, best_name, test_instances)
    table = results.drop(columns="gaps")
    print_table(table)

    print_header("4. СТІЙКІСТЬ ДО ЗМІНИ ВАНТАЖНОСТІ (без донавчання)")
    robustness = robustness_test(models[best_name], best_name)
    print_table(robustness)

    print_header("5. РОЗВ'ЯЗОК ДЕМОНСТРАЦІЙНОГО ПРИКЛАДУ")
    demo = test_instances[0]
    routes = plot_solutions(models[best_name], best_name, demo, "fig3_routes.png")
    for title, route in routes.items():
        length = route_length(route, distance_matrix(demo["coords"]))
        print(f"{title:<20}: {length:.3f} | {' → '.join(map(str, route))}")
    plot_policy_heatmap(models[best_name], best_name, demo, "fig4_policy_heatmap.png")
    plot_comparison(results, robustness, best_name, "fig5_comparison.png")

    summary.to_csv("training_summary.csv", index=False, float_format="%.5f")
    table.to_csv("test_results.csv", index=False, float_format="%.5f")
    robustness.to_csv("robustness.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
