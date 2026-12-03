import time
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from data_loader import SemiSyntheticGenerator, ERROR_TYPES, signed_log
from anomaly_methods import CLASSIC, ADAPTIVE, TRANSFORMS, RESTORERS, anomaly_score, restore

CALIBRATION_SEEDS = range(100, 112)
TEST_SEEDS = range(0, 30)


def configurations() -> list:
    return [(m, t) for m in CLASSIC for t in TRANSFORMS] + [(ADAPTIVE, "власна")]


def detection_metrics(truth: np.ndarray, found: np.ndarray) -> tuple:
    tp = np.sum(truth & found)
    precision = tp / max(found.sum(), 1)
    recall = tp / max(truth.sum(), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return float(precision), float(recall), float(f1)


def calibrate(generator: SemiSyntheticGenerator, share: float = 0.05) -> dict:
    # Поріг кожної конфігурації обирається за максимумом середнього F1 на окремих калібрувальних реалізаціях
    cases = [generator.corrupt(seed, share) for seed in CALIBRATION_SEEDS]
    thresholds = {}
    for method, kind in configurations():
        scores = [anomaly_score(dirty, method, kind) for _, dirty, _, _ in cases]
        grid = np.unique(np.quantile(np.concatenate(scores), np.linspace(0.70, 0.995, 120)))
        quality = [np.mean([detection_metrics(c[2], s > k)[2] for c, s in zip(cases, scores)]) for k in grid]
        thresholds[(method, kind)] = float(grid[int(np.argmax(quality))])
    return thresholds


def controlled_experiment(generator, thresholds: dict, share: float = 0.05, grouped: bool = False,
                          configs: list = None) -> tuple:
    cases = [generator.corrupt(seed, share, grouped) for seed in TEST_SEEDS]
    rows, type_rows = [], []
    for method, kind in configs or configurations():
        metrics, errors, hits = [], [], {t: [0, 0] for t in ERROR_TYPES}
        elapsed = 0.0
        for clean, dirty, truth, kinds in cases:
            start = time.perf_counter()
            found = anomaly_score(dirty, method, kind) > thresholds[(method, kind)]
            elapsed += time.perf_counter() - start
            metrics.append(detection_metrics(truth, found))
            repaired = restore(dirty, found, RESTORERS[2])
            errors.append(np.sqrt(np.mean((signed_log(repaired) - signed_log(clean)) ** 2)))
            for t in ERROR_TYPES:
                hits[t][0] += int(np.sum(found & (kinds == t)))
                hits[t][1] += int(np.sum(kinds == t))
        precision, recall, f1 = np.mean(metrics, axis=0)
        rows.append({
            "Метод": method, "Перетворення": kind, "Поріг": thresholds[(method, kind)],
            "Precision": precision, "Recall": recall, "F1": f1, "F1_std": np.std([m[2] for m in metrics]),
            "RMSE_лог": float(np.mean(errors)), "Час_мс": elapsed / len(cases) * 1000.0,
        })
        type_rows.append({"Метод": method, "Перетворення": kind,
                          **{t: hits[t][0] / max(hits[t][1], 1) for t in ERROR_TYPES}})
    return pd.DataFrame(rows), pd.DataFrame(type_rows)


def best_per_method(table: pd.DataFrame) -> pd.DataFrame:
    best = table.loc[table.groupby("Метод", sort=False)["F1"].idxmax()]
    return best.sort_values("F1", ascending=False).reset_index(drop=True)


def share_study(generator, thresholds: dict, configs: list, shares=(0.02, 0.05, 0.10, 0.20)) -> pd.DataFrame:
    frames = []
    for share in shares:
        table, _ = controlled_experiment(generator, thresholds, share, False, configs)
        frames.append(table.assign(Частка=share, Тип="поодинокі"))
    table, _ = controlled_experiment(generator, thresholds, 0.10, True, configs)
    frames.append(table.assign(Частка=0.10, Тип="групові"))
    return pd.concat(frames, ignore_index=True)


def restoration_study(generator, thresholds: dict, config: tuple, share: float = 0.05) -> pd.DataFrame:
    rows = []
    cases = [generator.corrupt(seed, share) for seed in TEST_SEEDS]
    for how in ("без обробки",) + RESTORERS:
        for source in ("істинна маска", "виявлена маска"):
            full, points = [], []
            for clean, dirty, truth, _ in cases:
                mask = truth if source == "істинна маска" else anomaly_score(dirty, *config) > thresholds[config]
                repaired = dirty if how == "без обробки" else restore(dirty, mask, how)
                delta = signed_log(repaired) - signed_log(clean)
                full.append(np.sqrt(np.mean(delta ** 2)))
                ratio = np.abs(repaired[truth] - clean[truth]) / np.maximum(np.abs(clean[truth]), 1.0)
                points.append(np.median(ratio) * 100.0)
            rows.append({"Відновлення": how, "Маска": source, "RMSE_лог": np.mean(full),
                         "Медіанна_відн_похибка_%": np.mean(points)})
    return pd.DataFrame(rows)


def forecast_effect(variants: dict, raw: np.ndarray, trusted: np.ndarray, start: int = 200,
                    horizon: int = 7) -> pd.DataFrame:
    # Прогноз Холта–Вінтерса на 7 днів із ковзним початком. Кожен метод очищує лише передісторію (без витоку
    # майбутнього); похибка рахується на точках, які позначив не більш ніж один метод
    rows = []
    for name, cleaner in variants.items():
        errors = []
        for origin in range(start, len(raw) - horizon, horizon):
            history = signed_log(cleaner(raw[:origin]))
            model = ExponentialSmoothing(history[-120:], trend="add", damped_trend=True,
                                         seasonal="add", seasonal_periods=7,
                                         initialization_method="estimated").fit()
            predicted = model.forecast(horizon)
            window = slice(origin, origin + horizon)
            keep = trusted[window]
            errors.extend((predicted - signed_log(raw[window]))[keep])
        errors = np.array(errors)
        rows.append({"Вхідні дані": name, "RMSE_лог": float(np.sqrt(np.mean(errors ** 2))),
                     "MAE_лог": float(np.mean(np.abs(errors))), "Точок": len(errors)})
    return pd.DataFrame(rows)


def verification_test() -> dict:
    rng = np.random.default_rng(1)
    t = np.arange(300)
    values = np.round(1000 + 200 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 20, len(t)))
    positions = np.array([30, 90, 150, 210, 270])
    values[positions] = [9000, -500, 0, 12000, -3000]
    result = {}
    for method, kind in (("Фільтр Хампеля", "лог−тиждень"), (ADAPTIVE, "власна")):
        found = np.flatnonzero(anomaly_score(values, method, kind) > 6.0)
        result[method] = (int(np.isin(positions, found).sum()), int((~np.isin(found, positions)).sum()))
    return result
