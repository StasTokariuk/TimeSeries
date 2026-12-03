import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

from data_loader import load_series, signed_log, SemiSyntheticGenerator, ERROR_TYPES
from anomaly_methods import CLASSIC, ADAPTIVE, TRANSFORMS, RESTORERS, anomaly_score, restore
from experiments import (
    calibrate, controlled_experiment, best_per_method, share_study, restoration_study,
    forecast_effect, verification_test, TEST_SEEDS,
)

plt.rcParams["figure.figsize"] = (16, 10)
plt.rcParams["font.size"] = 10
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def print_header(title: str):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_table(df: pd.DataFrame, digits: int = 3):
    print(df.to_string(index=False, float_format=lambda x: f"{x:.{digits}f}"))


def finish(filename: str):
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_series(series: pd.Series):
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    fig.suptitle("Реальний часовий ряд: добова кількість випадків COVID-19 у Франції (JHU CSSE)",
                 fontsize=14, fontweight="bold")
    negative = series < 0
    zero = series == 0
    axes[0].plot(series.index, series, color="steelblue", linewidth=1)
    axes[0].scatter(series.index[negative], series[negative], color="red", zorder=3, label="Від'ємні значення")
    axes[0].set_title("1. Вихідний ряд у натуральних одиницях")
    logged = pd.Series(signed_log(series.to_numpy()), index=series.index)
    axes[1].plot(series.index, logged, color="seagreen", linewidth=1)
    axes[1].scatter(series.index[negative], logged[negative], color="red", zorder=3, label="Від'ємні значення")
    axes[1].scatter(series.index[zero], logged[zero], color="black", zorder=3, label="Нульові значення")
    axes[1].set_title("2. Знаковий логарифм sign(y)·lg(1+|y|)")
    week = logged - logged.rolling(7, center=True, min_periods=4).median()
    axes[2].plot(series.index, week, color="darkorange", linewidth=1)
    axes[2].set_title("3. Відхилення від тижневої медіани (лог-шкала)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].legend(loc="lower right")
    finish("fig1_series.png")


def plot_controlled(table: pd.DataFrame, best: pd.DataFrame, shares: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    fig.suptitle("Контрольований експеримент: якість виявлення грубих значень", fontsize=14, fontweight="bold")
    matrix = table[table["Метод"] != ADAPTIVE].pivot(index="Метод", columns="Перетворення", values="F1")
    matrix = matrix.loc[list(CLASSIC), list(TRANSFORMS)]
    image = axes[0, 0].imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    axes[0, 0].set_xticks(range(len(TRANSFORMS)), TRANSFORMS)
    axes[0, 0].set_yticks(range(len(CLASSIC)), list(CLASSIC))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0, 0].text(j, i, f"{matrix.iat[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axes[0, 0].set_title("1. F1 залежно від методу та перетворення даних")
    fig.colorbar(image, ax=axes[0, 0])

    y = np.arange(len(best))
    axes[0, 1].barh(y - 0.2, best["Precision"], 0.4, label="Precision", color="steelblue", edgecolor="black")
    axes[0, 1].barh(y + 0.2, best["Recall"], 0.4, label="Recall", color="darkorange", edgecolor="black")
    axes[0, 1].set_yticks(y, best["Метод"])
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlim(0, 1.05)
    axes[0, 1].set_title("2. Precision і Recall (найкраще перетворення кожного методу)")
    axes[0, 1].legend(loc="lower left")

    single = shares[shares["Тип"] == "поодинокі"]
    for method in best["Метод"].head(5):
        part = single[single["Метод"] == method]
        axes[1, 0].plot(part["Частка"] * 100, part["F1"], marker="o", linewidth=2, label=method)
    axes[1, 0].set_xlabel("Частка грубих значень, %")
    axes[1, 0].set_ylabel("F1")
    axes[1, 0].set_title("3. Стійкість до частки аномалій (5 найкращих методів)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.5)

    ten = shares[np.isclose(shares["Частка"], 0.10)]
    for shift, kind, color in ((-0.2, "поодинокі", "seagreen"), (0.2, "групові", "crimson")):
        part = ten[ten["Тип"] == kind].set_index("Метод").loc[best["Метод"]]
        axes[1, 1].barh(y + shift, part["F1"], 0.4, label=kind, color=color, edgecolor="black")
    axes[1, 1].set_yticks(y, best["Метод"])
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("4. Поодинокі та групові аномалії (частка 10 %), F1")
    axes[1, 1].legend(loc="lower right")
    finish("fig2_controlled_experiment.png")


def plot_types_and_restoration(types: pd.DataFrame, best: pd.DataFrame, restoration: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    fig.suptitle("Чутливість до типів грубих значень та способи відновлення", fontsize=14, fontweight="bold")
    keys = list(zip(best["Метод"], best["Перетворення"]))
    matrix = types.set_index(["Метод", "Перетворення"]).loc[keys, list(ERROR_TYPES)]
    image = axes[0].imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(ERROR_TYPES)), ERROR_TYPES)
    axes[0].set_yticks(range(len(best)), best["Метод"])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0].text(j, i, f"{matrix.iat[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axes[0].set_title("1. Recall за типами помилок")
    fig.colorbar(image, ax=axes[0])

    shown = restoration[restoration["Відновлення"] != "без обробки"]
    x = np.arange(len(RESTORERS))
    for shift, source, color in ((-0.2, "істинна маска", "steelblue"), (0.2, "виявлена маска", "darkorange")):
        part = shown[shown["Маска"] == source]
        axes[1].bar(x + shift, part["RMSE_лог"], 0.4, label=source, color=color, edgecolor="black")
    raw = restoration.loc[restoration["Відновлення"] == "без обробки", "RMSE_лог"].iloc[0]
    axes[1].set_xticks(x, RESTORERS)
    axes[1].set_title(f"2. RMSE відновленого ряду (лог-шкала); без обробки = {raw:.3f}")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()
    finish("fig3_types_and_restoration.png")


def plot_real(series: pd.Series, masks: dict, best: pd.DataFrame, repaired: np.ndarray, leader: str):
    fig = plt.figure(figsize=(17, 12))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    fig.suptitle("Застосування алгоритмів до реального ряду", fontsize=14, fontweight="bold")
    top = fig.add_subplot(grid[0, :])
    logged = signed_log(series.to_numpy())
    top.plot(series.index, logged, color="lightgray", linewidth=1.2, label="Вихідний ряд")
    top.plot(series.index, signed_log(repaired), color="black", linewidth=1.1, label="Після очищення")
    found = masks[leader]
    top.scatter(series.index[found], logged[found], color="red", s=28, zorder=3, label="Виявлені аномалії")
    top.set_title(f"1. Метод «{leader}»: виявлення та відновлення (знаковий логарифм)")
    top.grid(True, alpha=0.3)
    top.legend(loc="lower right")

    left = fig.add_subplot(grid[1, 0])
    names = list(best["Метод"])
    strip = np.array([masks[n] for n in names], dtype=float)
    left.imshow(strip, aspect="auto", cmap="Reds", interpolation="nearest")
    ticks = np.linspace(0, len(series) - 1, 6).astype(int)
    left.set_xticks(ticks, [series.index[i].strftime("%Y-%m") for i in ticks])
    left.set_yticks(range(len(names)), names)
    left.set_title("2. Карта спрацювань методів у часі")

    right = fig.add_subplot(grid[1, 1])
    jaccard = np.array([[np.sum(masks[a] & masks[b]) / max(np.sum(masks[a] | masks[b]), 1) for b in names]
                        for a in names])
    image = right.imshow(jaccard, cmap="Blues", vmin=0, vmax=1)
    right.set_xticks(range(len(names)), range(1, len(names) + 1))
    right.set_yticks(range(len(names)), [f"{i + 1}. {n}" for i, n in enumerate(names)])
    for i in range(len(names)):
        for j in range(len(names)):
            right.text(j, i, f"{jaccard[i, j]:.1f}", ha="center", va="center", fontsize=8)
    right.set_title("3. Узгодженість методів (коефіцієнт Жаккара)")
    fig.colorbar(image, ax=right)
    finish("fig4_real_series.png")


def main():
    series = load_series()
    y = series.to_numpy(dtype=float)

    print_header("1. ВЛАСТИВОСТІ РЕАЛЬНОГО ЧАСОВОГО РЯДУ")
    weekday = pd.Series(signed_log(y), index=series.index).groupby(series.index.dayofweek).median()
    properties = {
        "Період": f"{series.index[0].date()} .. {series.index[-1].date()}",
        "N": len(y), "Середнє": y.mean(), "Медіана": np.median(y), "СКВ": y.std(), "Min": y.min(), "Max": y.max(),
        "Від'ємних": int((y < 0).sum()), "Нульових": int((y == 0).sum()),
        "Асиметрія": series.skew(), "Ексцес": series.kurt(),
        "ADF p-value": adfuller(y)[1],
        "Розмах тижневої хвилі (лог)": weekday.max() - weekday.min(),
    }
    for key, value in properties.items():
        print(f"{key:<30}: {value:.4f}" if isinstance(value, float) else f"{key:<30}: {value}")
    plot_series(series)

    print_header("2. ВЕРИФІКАЦІЯ НА МОДЕЛЬНОМУ РЯДІ З 5 ВІДОМИМИ ГРУБИМИ ЗНАЧЕННЯМИ")
    for method, (hit, false) in verification_test().items():
        print(f"{method:<24}: знайдено {hit} із 5, хибних спрацювань {false}")

    print_header("3. КАЛІБРУВАННЯ ПОРОГІВ І КОНТРОЛЬОВАНИЙ ЕКСПЕРИМЕНТ (5 % грубих значень)")
    generator = SemiSyntheticGenerator(series)
    thresholds = calibrate(generator)
    table, types = controlled_experiment(generator, thresholds)
    best = best_per_method(table)
    print_table(table)
    print_header("4. НАЙКРАЩЕ ПЕРЕТВОРЕННЯ ДЛЯ КОЖНОГО МЕТОДУ")
    print_table(best)
    print_table(types.set_index(["Метод", "Перетворення"]).loc[list(zip(best["Метод"], best["Перетворення"]))].reset_index())

    configs = list(zip(best["Метод"], best["Перетворення"]))
    shares = share_study(generator, thresholds, configs)
    print_header("5. ЗАЛЕЖНІСТЬ F1 ВІД ЧАСТКИ ТА ХАРАКТЕРУ АНОМАЛІЙ")
    pivot = shares.assign(Умова=shares["Тип"] + " " + (shares["Частка"] * 100).round().astype(int).astype(str) + "%")
    pivot = pivot.pivot(index="Метод", columns="Умова", values="F1").loc[best["Метод"]].reset_index()
    print_table(pivot)

    leader = configs[0]
    restoration = restoration_study(generator, thresholds, leader)
    print_header(f"6. СПОСОБИ ВІДНОВЛЕННЯ (детектор: {leader[0]})")
    print_table(restoration, 4)

    print_header("7. РЕАЛЬНИЙ РЯД")
    masks = {m: anomaly_score(y, m, t) > thresholds[(m, t)] for m, t in configs}
    negative = y < 0
    stack = np.array(list(masks.values()))
    real = pd.DataFrame([{
        "Метод": m, "Виявлено": int(mask.sum()), "Частка_%": mask.mean() * 100,
        "Від'ємні_знайдено": f"{int((mask & negative).sum())}/{int(negative.sum())}",
        "Підтверджено_більшістю_%": np.mean(stack.sum(axis=0)[mask] > len(masks) / 2) * 100 if mask.any() else 0.0,
    } for m, mask in masks.items()])
    print_table(real, 1)

    repaired = restore(y, masks[leader[0]], RESTORERS[2])
    trusted = stack.sum(axis=0) <= 1
    variants = {"без очищення": lambda history: history}
    for method, kind in configs:
        variants[method] = lambda h, m=method, k=kind: restore(h, anomaly_score(h, m, k) > thresholds[(m, k)], RESTORERS[2])
    effect = forecast_effect(variants, y, trusted)
    print_header("8. ВПЛИВ ОЧИЩЕННЯ НА ПРОГНОЗ (Holt–Winters, горизонт 7 днів)")
    print_table(effect, 4)

    listing = pd.DataFrame({"Дата": series.index.date, "Вихідне": y, "Очищене": repaired})[masks[leader[0]]]
    print_header("9. ПРИКЛАДИ ВИПРАВЛЕНИХ ЗНАЧЕНЬ")
    print_table(listing.reindex(listing["Вихідне"].sub(listing["Очищене"]).abs().sort_values(ascending=False).index).head(10), 0)

    plot_controlled(table, best, shares)
    plot_types_and_restoration(types, best, restoration)
    plot_real(series, masks, best, repaired, leader[0])

    table.to_csv("results_controlled.csv", index=False, float_format="%.5f")
    best.to_csv("results_best.csv", index=False, float_format="%.5f")
    types.to_csv("results_types.csv", index=False, float_format="%.5f")
    shares.to_csv("results_shares.csv", index=False, float_format="%.5f")
    restoration.to_csv("results_restoration.csv", index=False, float_format="%.5f")
    real.to_csv("results_real.csv", index=False, float_format="%.3f")
    effect.to_csv("results_forecast.csv", index=False, float_format="%.5f")
    pd.DataFrame({"Date": series.index, "Cases": y, "Cleaned": repaired,
                  "Anomaly": masks[leader[0]].astype(int)}).to_csv("cleaned_series.csv", index=False)


if __name__ == "__main__":
    main()
