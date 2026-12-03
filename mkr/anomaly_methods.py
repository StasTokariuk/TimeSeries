import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from statsmodels.tsa.seasonal import STL

from data_loader import signed_log, inverse_signed_log

TRANSFORMS = ("рівні", "лог", "лог−тиждень")


def robust_sigma(values: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(values - np.median(values))) + 1e-9)


def weekly_profile(logged: np.ndarray, window: int = 57) -> np.ndarray:
    series = pd.Series(logged)
    deviation = series - series.rolling(7, center=True, min_periods=4).median()
    profile = np.zeros(len(series))
    for day in range(7):
        part = deviation.iloc[day::7]
        profile[day::7] = part.rolling(window // 7 + 1, center=True, min_periods=3).median().bfill().ffill()
    return profile


def transform(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "рівні":
        return values.astype(float)
    logged = signed_log(values)
    if kind == "лог":
        return logged
    return logged - weekly_profile(logged)


# Кожен метод повертає оцінку аномальності; точка аномальна, якщо оцінка > поріг k
def score_zscore(x: np.ndarray) -> np.ndarray:
    return np.abs(x - x.mean()) / (x.std() + 1e-9)


def score_iqr(x: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(x, [25, 75])
    return np.maximum(q1 - x, x - q3) / (q3 - q1 + 1e-9)


def score_rolling_z(x: np.ndarray, window: int = 29) -> np.ndarray:
    half = window // 2
    scores = np.zeros(len(x))
    for i in range(len(x)):
        neighbours = np.concatenate([x[max(i - half, 0):i], x[i + 1:i + half + 1]])
        scores[i] = abs(x[i] - neighbours.mean()) / (neighbours.std() + 1e-9)
    return scores


def score_hampel(x: np.ndarray, window: int = 15) -> np.ndarray:
    half = window // 2
    floor = 0.25 * robust_sigma(np.diff(x))
    scores = np.zeros(len(x))
    for i in range(len(x)):
        part = x[max(i - half, 0):i + half + 1]
        scores[i] = abs(x[i] - np.median(part)) / max(robust_sigma(part), floor)
    return scores


def score_sliding_lsm(x: np.ndarray, window: int = 21, degree: int = 2, iterations: int = 4) -> np.ndarray:
    half = window // 2
    floor = 0.25 * robust_sigma(np.diff(x))
    scores = np.zeros(len(x))
    for i in range(len(x)):
        lo = max(min(i - half, len(x) - window), 0)
        t = np.arange(lo, lo + window) - i
        part = x[lo:lo + window]
        design = np.vander(t.astype(float), degree + 1, increasing=True)
        weights = np.ones(window)
        for _ in range(iterations):
            beta = np.linalg.lstsq(design * weights[:, None], part * weights, rcond=None)[0]
            resid = part - design @ beta
            scale = max(robust_sigma(resid), floor)
            u = np.clip(resid / (4.685 * scale), -1.0, 1.0)
            weights = 1.0 - u ** 2
        scores[i] = abs(x[i] - beta[0]) / scale
    return scores


def score_stl(x: np.ndarray) -> np.ndarray:
    resid = STL(x, period=7, seasonal=13, robust=True).fit().resid
    resid = np.asarray(resid)
    return np.abs(resid - np.median(resid)) / robust_sigma(resid)


def _features(x: np.ndarray) -> np.ndarray:
    series = pd.Series(x)
    local = series - series.rolling(15, center=True, min_periods=5).median()
    features = np.column_stack([x, local, series.diff().fillna(0.0), series.diff(-1).fillna(0.0)])
    return (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-9)


def score_isolation_forest(x: np.ndarray) -> np.ndarray:
    features = _features(x)
    model = IsolationForest(n_estimators=100, random_state=42).fit(features)
    return -model.score_samples(features)


def score_lof(x: np.ndarray) -> np.ndarray:
    model = LocalOutlierFactor(n_neighbors=35)
    model.fit(_features(x))
    return -model.negative_outlier_factor_


def score_adaptive(values: np.ndarray, window: int = 21, passes: int = 3, k_inner: float = 4.0) -> np.ndarray:
    # Оригінальний алгоритм: лог-шкала, ітеративне вилучення тижневої хвилі та локальний масштаб
    logged = signed_log(values)
    mask = values <= 0
    half = window // 2
    for _ in range(passes):
        clean = pd.Series(np.where(mask, np.nan, logged)).interpolate(limit_direction="both").to_numpy()
        profile = weekly_profile(clean)
        flat = clean - profile
        trend = pd.Series(flat).rolling(window, center=True, min_periods=5).median().to_numpy()
        resid = logged - profile - trend
        usable = np.where(mask, np.nan, resid)
        floor = 0.5 * robust_sigma(usable[~mask])
        scale = np.empty(len(values))
        for i in range(len(values)):
            part = usable[max(i - 2 * half, 0):i + 2 * half + 1]
            part = part[~np.isnan(part)]
            scale[i] = max(robust_sigma(part), floor) if len(part) > 4 else floor
        scores = np.abs(resid) / scale
        mask = (scores > k_inner) | (values <= 0)
    return np.where(values < 0, 1e6, scores)


CLASSIC = {
    "3σ (глобальний)": score_zscore,
    "IQR Тьюкі": score_iqr,
    "Ковзний Z-score": score_rolling_z,
    "Фільтр Хампеля": score_hampel,
    "Ковзний МНК": score_sliding_lsm,
    "STL + MAD": score_stl,
    "Isolation Forest": score_isolation_forest,
    "Local Outlier Factor": score_lof,
}
ADAPTIVE = "Адаптивний (власний)"


def anomaly_score(values: np.ndarray, method: str, kind: str) -> np.ndarray:
    if method == ADAPTIVE:
        return score_adaptive(values)
    return CLASSIC[method](transform(values, kind))


def restore(values: np.ndarray, mask: np.ndarray, how: str) -> np.ndarray:
    logged = signed_log(values)
    gaps = pd.Series(np.where(mask, np.nan, logged))
    if how == "лінійна інтерполяція":
        filled = gaps.interpolate(limit_direction="both")
    elif how == "ковзна медіана":
        median = gaps.rolling(15, center=True, min_periods=1).median()
        filled = gaps.fillna(median).interpolate(limit_direction="both")
    else:
        rough = gaps.interpolate(limit_direction="both").to_numpy()
        profile = weekly_profile(rough)
        flat = pd.Series(np.where(mask, np.nan, logged - profile)).interpolate(limit_direction="both")
        trend = flat.rolling(7, center=True, min_periods=1).median()
        filled = gaps.fillna(trend + profile)
    return np.where(mask, np.round(inverse_signed_log(filled.to_numpy())), values)


RESTORERS = ("лінійна інтерполяція", "ковзна медіана", "тренд + тижневий профіль")
