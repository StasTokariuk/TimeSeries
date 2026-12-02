import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from data_preprocessing import (
    fetch_exchange_rate_series,
    clean_anomalies,
    analyze_series,
    split_boundaries,
    generate_synthetic_series,
)
from models_three_classes import set_reproducibility, CLASS_APPROX, CLASS_STAT, CLASS_DEEP, CLASS_BASE
from integral_evaluation import (
    HORIZON,
    ENSEMBLE_NAME,
    CRITERIA_WEIGHTS,
    run_technology,
    extrapolate_future,
    horizon_rmse,
    true_matrix,
)

plt.rcParams["figure.figsize"] = (16, 10)
plt.rcParams["font.size"] = 10
os.chdir(os.path.dirname(os.path.abspath(__file__)))

FUTURE_STEPS = 60  # робочих днів (приблизно 3 місяці)
CLASS_COLORS = {
    CLASS_BASE: "gray",
    CLASS_APPROX: "steelblue",
    CLASS_STAT: "seagreen",
    CLASS_DEEP: "darkorange",
    "Ансамбль": "crimson",
}


def print_header(title: str):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_table(df: pd.DataFrame, digits: int = 4):
    print(df.to_string(index=False, float_format=lambda x: f"{x:.{digits}f}"))


def plot_technology_scheme(filename: str = "fig1_technology_scheme.png"):
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.2, 12)
    ax.axis("off")
    ax.set_title("Структурна схема технології багатофакторної обробки часового ряду",
                 fontsize=15, fontweight="bold")

    def box(x, y, w, h, text, color):
        ax.add_patch(patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.2",
            linewidth=1.5, edgecolor="#2C3E50", facecolor=color))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5, fontweight="bold")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.8, color="#34495E"))

    box(4.5, 10.5, 7, 1.0, "1. Отримання даних: API НБУ (курс EUR/UAH) + CSV-кеш", "#D6EAF8")
    box(4.5, 8.9, 7, 1.0, "2. Препроцесінг: робочі дні, фільтр Хампеля,\nADF / KPSS / Hurst / декомпозиція", "#D6EAF8")
    box(4.5, 7.3, 7, 1.0, "3. Хронологічний поділ: Train → Validation → Test", "#EBDEF0")
    box(0.3, 4.7, 4.7, 1.8, "Клас 1. АПРОКСИМАЦІЯ\nМНК-поліном (глобальний)\nМНК-поліном (ковзний)\nТренд + гармоніки Фур'є", "#D4E6F1")
    box(5.65, 4.7, 4.7, 1.8, "Клас 2. СТАТИСТИЧНЕ НАВЧАННЯ\nHolt (damped), ARIMA\nRidge-регресія\nRandom Forest", "#D5F5E3")
    box(11.0, 4.7, 4.7, 1.8, "Клас 3. ГЛИБИННЕ НАВЧАННЯ\nMLP\n1D-CNN\nLSTM", "#FDEBD0")
    box(4.5, 2.9, 7, 1.0, "4. Багатофакторна оцінка: RMSE, MAE, RMSE(h=20),\nточність напрямку, час → згортка Вороніна", "#FCF3CF")
    box(4.5, 1.4, 7, 0.9, "5. Інтегрований ансамбль (найкраща модель кожного класу)", "#FADBD8")
    box(4.5, 0.0, 7, 0.8, "6. Екстраполяція +60 робочих днів, довірчий інтервал", "#FADBD8")

    arrow(8, 10.42, 8, 9.98)
    arrow(8, 8.82, 8, 8.38)
    for x in (2.65, 8.0, 13.35):
        arrow(8, 7.22, x, 6.6)
        arrow(x, 4.62, 8, 3.98)
    arrow(8, 2.82, 8, 2.38)
    arrow(8, 1.32, 8, 0.88)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_data_analysis(series, props, train_end, val_end, filename: str = "fig2_data_analysis.png"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Аналіз властивостей реального часового ряду: офіційний курс НБУ EUR/UAH",
                 fontsize=14, fontweight="bold")

    axes[0, 0].plot(series.index, series, color="black", linewidth=1.3, label="Курс EUR/UAH")
    axes[0, 0].plot(series.index, props["decomp"].trend, color="crimson", linewidth=1.8, label="Тренд")
    axes[0, 0].axvline(series.index[train_end], color="goldenrod", linestyle="--", label="Початок Validation")
    axes[0, 0].axvline(series.index[val_end], color="purple", linestyle="--", label="Початок Test")
    axes[0, 0].set_title("1. Часовий ряд, тренд та хронологічний поділ")
    axes[0, 0].set_ylabel("грн за 1 EUR")
    axes[0, 0].legend()

    returns = props["returns"] * 100
    axes[0, 1].plot(series.index[1:], returns, color="steelblue", linewidth=0.8)
    axes[0, 1].set_title("2. Логарифмічні прирости (стаціонарна форма ряду)")
    axes[0, 1].set_ylabel("%")

    axes[1, 0].hist(returns, bins=60, density=True, color="seagreen", edgecolor="black", alpha=0.75)
    grid = np.linspace(returns.min(), returns.max(), 300)
    normal = np.exp(-0.5 * ((grid - returns.mean()) / returns.std()) ** 2) / (returns.std() * np.sqrt(2 * np.pi))
    axes[1, 0].plot(grid, normal, color="crimson", linewidth=1.8, label="Нормальний закон")
    axes[1, 0].set_title("3. Гістограма приростів")
    axes[1, 0].set_xlabel("%")
    axes[1, 0].legend()

    acf_vals = props["acf_returns"]
    bound = 1.96 / np.sqrt(len(returns))
    axes[1, 1].bar(np.arange(1, len(acf_vals)), acf_vals[1:], color="darkorange", edgecolor="black")
    axes[1, 1].axhline(bound, color="gray", linestyle="--")
    axes[1, 1].axhline(-bound, color="gray", linestyle="--", label="95 % межі білого шуму")
    axes[1, 1].set_title("4. Автокореляційна функція приростів")
    axes[1, 1].set_xlabel("Лаг, робочі дні")
    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_test_forecasts(series, tech, val_end, filename: str = "fig3_test_forecasts.png"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Прогнозування на тестовій ділянці моделями трьох класів та ансамблем",
                 fontsize=14, fontweight="bold")
    y = series.to_numpy()
    dates = series.index[val_end:]
    results, test_df = tech["results"], tech["test_df"]
    palette = ["steelblue", "seagreen", "darkorange", "purple"]

    panels = [(axes[0, 0], CLASS_APPROX, "1. Апроксимація"), (axes[0, 1], CLASS_STAT, "2. Статистичне навчання"),
              (axes[1, 0], CLASS_DEEP, "3. Глибинне навчання")]
    for ax, cls, title in panels:
        ax.plot(dates, y[val_end:], color="black", linewidth=2, label="Факт")
        for color, name in zip(palette, test_df.loc[test_df["Клас"] == cls, "Модель"]):
            ax.plot(dates, results[name]["test_pred"][:, 0], color=color, linewidth=1.2, label=name)
        ax.set_title(f"{title}: однокроковий прогноз")

    ax = axes[1, 1]
    ax.plot(dates, y[val_end:], color="black", linewidth=2, label="Факт")
    pred = results[ENSEMBLE_NAME]["test_pred"]
    for k, start in enumerate(range(0, len(dates) - HORIZON + 1, HORIZON)):
        ax.plot(dates[start:start + HORIZON], pred[start], color="crimson", linewidth=1.8,
                label=f"Ансамбль, горизонт {HORIZON} днів" if k == 0 else None)
        ax.plot(dates[start], pred[start, 0], "o", color="crimson", markersize=4)
    ax.set_title("4. Ансамбль: багатокроковий прогноз від послідовних точок старту")

    for ax in axes.flat:
        ax.set_ylabel("грн за 1 EUR")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
        ax.tick_params(axis="x", rotation=20)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_multifactor(series, tech, val_end, filename: str = "fig4_multifactor_evaluation.png"):
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Багатофакторний аналіз та інтегрована оцінка результатів", fontsize=14, fontweight="bold")
    df = tech["test_df"].sort_values("Integral", ascending=False)
    colors = [CLASS_COLORS[c] for c in df["Клас"]]

    axes[0, 0].barh(df["Модель"], df["Integral"], color=colors, edgecolor="black")
    axes[0, 0].set_title("1. Інтегрована оцінка (згортка Вороніна), менше — краще")
    for i, v in enumerate(df["Integral"]):
        axes[0, 0].text(v + 0.1, i, f"{v:.3f}", va="center", fontsize=8.5)
    axes[0, 0].set_xlim(0, df["Integral"].max() * 1.15)

    criteria = list(CRITERIA_WEIGHTS)
    ordered = tech["test_df"]
    matrix = ordered[criteria].to_numpy(dtype=float)
    matrix = matrix / (1.1 * matrix.max(axis=0))
    im = axes[0, 1].imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
    axes[0, 1].set_xticks(range(len(criteria)), criteria)
    axes[0, 1].set_yticks(range(len(ordered)), ordered["Модель"])
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            axes[0, 1].text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    axes[0, 1].set_title("2. Нормовані критерії (0 — найкраще, 1 — найгірше)")
    fig.colorbar(im, ax=axes[0, 1], fraction=0.04)

    y = series.to_numpy()
    true = true_matrix(y, tech["test_origins"], HORIZON, len(y))
    by_integral = tech["test_df"].set_index("Модель")["Integral"]
    shown = ["Naive (Random Walk)"] + tech["members"] + [ENSEMBLE_NAME]
    styles = ["gray", "steelblue", "seagreen", "darkorange", "crimson"]
    for color, name in zip(styles, shown):
        rmse = np.sqrt(np.nanmean((true - tech["results"][name]["test_pred"]) ** 2, axis=0))
        axes[1, 0].plot(np.arange(1, HORIZON + 1), rmse, color=color, linewidth=2,
                        label=f"{name} (Y = {by_integral[name]:.3f})")
    axes[1, 0].set_title("3. Зростання похибки з горизонтом прогнозу (Test)")
    axes[1, 0].set_xlabel("Горизонт, робочі дні")
    axes[1, 0].set_ylabel("RMSE, грн")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8.5)

    win = tech["test_df"].sort_values("Win_%")
    axes[1, 1].barh(win["Модель"], win["Win_%"], color=[CLASS_COLORS[c] for c in win["Клас"]], edgecolor="black")
    axes[1, 1].set_title("4. Чутливість: частка перемог (5000 наборів ваг)")
    axes[1, 1].set_xlabel("%")
    axes[1, 1].grid(True, axis="x", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(filename, dpi=150)
    plt.show()


def plot_extrapolation(series, forecasts, sigma, future_dates, filename: str = "fig5_extrapolation.png"):
    fig, ax = plt.subplots(figsize=(16, 8))
    history = series.iloc[-260:]
    ax.plot(history.index, history, color="black", linewidth=1.6, label="Фактичний курс (останні 260 днів)")
    palette = ["steelblue", "seagreen", "darkorange"]
    names = [n for n in forecasts if n != ENSEMBLE_NAME]
    for color, name in zip(palette, names):
        ax.plot(future_dates, forecasts[name], color=color, linestyle="--", linewidth=1.5, label=name)
    ens = forecasts[ENSEMBLE_NAME]
    ax.plot(future_dates, ens, color="crimson", linewidth=2.4, label=ENSEMBLE_NAME)
    ax.fill_between(future_dates, ens - 1.96 * sigma, ens + 1.96 * sigma, color="crimson", alpha=0.15,
                    label="Орієнтовний 95 % інтервал (±1.96·RMSE(h))")
    ax.axvline(series.index[-1], color="black", linestyle="-.", label="Межа спостереження")
    ax.set_title(f"Екстраполяція курсу EUR/UAH на {len(future_dates)} робочих днів за межі спостереження",
                 fontsize=14, fontweight="bold")
    ax.set_ylabel("грн за 1 EUR")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


def main():
    set_reproducibility(42)

    # ЕТАП 1: Дані, препроцесінг, аналіз властивостей
    raw = fetch_exchange_rate_series()
    series, n_anomalies = clean_anomalies(raw)
    props = analyze_series(series)
    y = series.to_numpy(dtype=float)
    train_end, val_end = split_boundaries(len(y))

    print_header("1. ДОСЛІДЖЕННЯ ВЛАСТИВОСТЕЙ ТА ПРЕПРОЦЕСІНГ ВХІДНИХ ДАНИХ")
    print(f"Спостережень N           : {props['N']} | заміщено аномалій: {n_anomalies}")
    print(f"Статистики рівня         : mean = {props['Mean']:.3f}, std = {props['Std']:.3f}, "
          f"min = {props['Min']:.3f}, max = {props['Max']:.3f}")
    print(f"ADF p-value              : рівень = {props['ADF_p_level']:.4f}, прирости = {props['ADF_p_returns']:.4f}")
    print(f"KPSS p-value (рівень)    : {props['KPSS_p_level']:.4f}")
    print(f"Сила тренду / сезонності : Ft = {props['Trend_Strength']:.4f}, Fs = {props['Seasonal_Strength']:.4f}")
    print(f"Показник Херста          : H = {props['Hurst']:.4f}")
    print(f"Прирости                 : std = {props['Returns_Std_%']:.4f} %, "
          f"ACF(1) = {props['ACF_ret_1']:.4f}, ACF(5) = {props['ACF_ret_5']:.4f}")
    print(f"Поділ вибірки            : Train = {train_end}, Validation = {val_end - train_end}, "
          f"Test = {len(y) - val_end} (з {series.index[val_end].date()})")

    plot_technology_scheme()
    plot_data_analysis(series, props, train_end, val_end)

    # ЕТАП 2: Верифікація технології на модельному ряді з відомими властивостями
    print_header("2. ВЕРИФІКАЦІЯ ТЕХНОЛОГІЇ НА МОДЕЛЬНОМУ РЯДІ (тренд + цикл + AR(1)-шум)")
    synth = generate_synthetic_series().to_numpy(dtype=float)
    s_train, s_val = split_boundaries(len(synth))
    synth_tech = run_technology(synth, s_train, s_val, verbose=False)
    synth_df = synth_tech["test_df"]
    print_table(synth_df[["Модель", "Клас", "RMSE_1", "RMSE_H", "R2_1", "DirAcc1_%", "Integral", "Ранг"]])
    naive_h = synth_df.loc[synth_df["Клас"] == CLASS_BASE, "RMSE_H"].iloc[0]
    ens_h = synth_df.loc[synth_df["Модель"] == ENSEMBLE_NAME, "RMSE_H"].iloc[0]
    print(f"Перевірка: RMSE(h) ансамблю = {ens_h:.4f}, Naive = {naive_h:.4f} -> "
          f"{'ПРОЙДЕНО' if ens_h < naive_h else 'НЕ ПРОЙДЕНО'}")

    # ЕТАП 3: Обробка реального ряду трьома класами алгоритмів
    print_header("3. НАВЧАННЯ МОДЕЛЕЙ ТРЬОХ КЛАСІВ НА РЕАЛЬНОМУ РЯДІ")
    tech = run_technology(y, train_end, val_end)

    print_header("4. БАГАТОФАКТОРНА ТАБЛИЦЯ ІНДИКАТОРІВ ЯКОСТІ (Test)")
    test_df = tech["test_df"]
    print_table(test_df[["Модель", "RMSE_1", "MAE_1", "MAPE_1_%", "R2_1", "RMSE_H"]])
    print()
    print_table(test_df[["Модель", "DirAcc1_%", "DirAccH_%", "Time_s", "Integral", "Integral_Q", "Win_%", "Ранг"]], 3)

    print_header("5. ІНТЕГРОВАНА ОЦІНКА КЛАСІВ АЛГОРИТМІВ ТА СКЛАД АНСАМБЛЮ")
    print_table(tech["class_df"])
    for name in tech["members"]:
        print(f"  Член ансамблю: {name:<26} вага = {tech['ens_weights'][name]:.4f}")

    # ЕТАП 4: Екстраполяція за межі спостереження
    forecasts = extrapolate_future(y, tech, FUTURE_STEPS)
    sigma = horizon_rmse(y, tech, FUTURE_STEPS)
    future_dates = pd.bdate_range(series.index[-1] + pd.offsets.BDay(1), periods=FUTURE_STEPS)

    print_header(f"6. ЕКСТРАПОЛЯЦІЯ НА {FUTURE_STEPS} РОБОЧИХ ДНІВ ЗА МЕЖІ СПОСТЕРЕЖЕННЯ")
    ens = forecasts[ENSEMBLE_NAME]
    rows = [{
        "Горизонт": h,
        "Дата": future_dates[h - 1].date(),
        "Прогноз": ens[h - 1],
        "Нижня 95%": ens[h - 1] - 1.96 * sigma[h - 1],
        "Верхня 95%": ens[h - 1] + 1.96 * sigma[h - 1],
    } for h in (1, 5, 10, 20, 40, 60)]
    print(f"Останнє фактичне значення: {y[-1]:.4f} грн ({series.index[-1].date()})")
    print_table(pd.DataFrame(rows))

    out = pd.DataFrame(forecasts, index=future_dates)
    out.index.name = "Date"
    out.to_csv("forecast_eur_uah.csv", float_format="%.4f")
    test_df.to_csv("kpi_test.csv", index=False, float_format="%.5f")

    # ЕТАП 5: Візуалізація
    plot_test_forecasts(series, tech, val_end)
    plot_multifactor(series, tech, val_end)
    plot_extrapolation(series, forecasts, sigma, future_dates)


if __name__ == "__main__":
    main()
