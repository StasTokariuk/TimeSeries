import os
import warnings
import requests
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss, acf

warnings.filterwarnings("ignore")

CURRENCY = "eur"
START_DATE = "20220801"
END_DATE = "20261130"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE_DIR, "nbu_eur_uah.csv")


def fetch_exchange_rate_series(
    currency: str = CURRENCY,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    cache_file: str = CACHE_FILE,
) -> pd.Series:
    if os.path.exists(cache_file):
        print(f"[INFO] Читання локального кешу: {os.path.basename(cache_file)}")
        df = pd.read_csv(cache_file, parse_dates=["Date"])
    else:
        print("[INFO] Завантаження даних API Національного банку України...")
        url = "https://bank.gov.ua/NBU_Exchange/exchange_site"
        params = {
            "start": start_date,
            "end": end_date,
            "valcode": currency,
            "sort": "exchangedate",
            "order": "asc",
            "json": "",
        }
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        rows = response.json()
        df = pd.DataFrame({
            "Date": pd.to_datetime([r["exchangedate"] for r in rows], format="%d.%m.%Y"),
            "Rate": [float(r["rate"]) for r in rows],
        })
        df.to_csv(cache_file, index=False)

    series = df.sort_values("Date").drop_duplicates("Date").set_index("Date")["Rate"]
    # У вихідні курс не встановлюється (дублює п'ятницю), тому залишаються лише робочі дні
    series = series[series.index.dayofweek < 5]
    print(f"[INFO] Отримано спостережень: N = {len(series)} робочих днів "
          f"({series.index[0].date()} .. {series.index[-1].date()})")
    return series


def clean_anomalies(series: pd.Series, window: int = 21, threshold: float = 5.0) -> tuple:
    values = series.to_numpy(dtype=float).copy()
    diffs = np.diff(values)
    n_found = 0
    for i in range(window, len(diffs) - 1):
        ref = diffs[i - window:i]
        med = np.median(ref)
        mad = 1.4826 * np.median(np.abs(ref - med))
        limit = threshold * max(mad, 1e-6)
        spike = abs(diffs[i] - med) > limit
        revert = abs(diffs[i + 1] - med) > limit and np.sign(diffs[i]) != np.sign(diffs[i + 1])
        if spike and revert:
            values[i + 1] = values[i] + med
            diffs[i] = med
            diffs[i + 1] = values[i + 2] - values[i + 1]
            n_found += 1
    return pd.Series(values, index=series.index, name=series.name), n_found


def hurst_exponent(values: np.ndarray, max_lag: int = 100) -> float:
    lags = np.arange(2, max_lag)
    tau = np.array([np.std(values[lag:] - values[:-lag]) for lag in lags])
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0])


def analyze_series(series: pd.Series, period: int = 261) -> dict:
    vals = series.to_numpy(dtype=float)
    returns = np.diff(np.log(vals))
    adf_level = adfuller(vals, autolag="AIC")
    adf_ret = adfuller(returns, autolag="AIC")
    kpss_level = kpss(vals, regression="c", nlags="auto")

    decomp = STL(series, period=period, robust=True).fit()
    var_resid = np.var(decomp.resid)
    ft = max(0.0, 1.0 - var_resid / max(np.var(decomp.trend + decomp.resid), 1e-12))
    fs = max(0.0, 1.0 - var_resid / max(np.var(decomp.seasonal + decomp.resid), 1e-12))

    acf_ret = acf(returns, nlags=30, fft=True)

    return {
        "N": len(vals),
        "Mean": float(vals.mean()),
        "Std": float(vals.std()),
        "Min": float(vals.min()),
        "Max": float(vals.max()),
        "ADF_p_level": float(adf_level[1]),
        "ADF_p_returns": float(adf_ret[1]),
        "KPSS_p_level": float(kpss_level[1]),
        "Trend_Strength": float(ft),
        "Seasonal_Strength": float(fs),
        "Hurst": hurst_exponent(vals),
        "Returns_Std_%": float(returns.std() * 100),
        "ACF_ret_1": float(acf_ret[1]),
        "ACF_ret_5": float(acf_ret[5]),
        "acf_returns": acf_ret,
        "returns": returns,
        "decomp": decomp,
    }


def split_boundaries(n: int, val_size: int = 130, test_size: int = 130) -> tuple:
    val_end = n - test_size
    train_end = val_end - val_size
    return train_end, val_end


def generate_synthetic_series(n: int = 1100, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0.0, 0.12)
    values = 40.0 + 0.008 * t + 0.9 * np.sin(2 * np.pi * t / 130.0) + noise
    index = pd.bdate_range("2022-08-01", periods=n)
    return pd.Series(values, index=index, name="Synthetic")
