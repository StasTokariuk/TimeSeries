import io
import os
import numpy as np
import pandas as pd
import requests
from statsmodels.tsa.seasonal import STL

URL = ("https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
       "csse_covid_19_data/csse_covid_19_time_series/time_series_covid19_confirmed_global.csv")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(BASE_DIR, "covid_france_daily.csv")
COUNTRY = "France"
START, END = "2020-03-01", "2022-05-31"
ERROR_TYPES = ("сплеск", "заниження", "нуль", "від'ємне")


def load_series() -> pd.Series:
    if not os.path.exists(CACHE_FILE):
        print("[INFO] Завантаження даних Johns Hopkins CSSE...")
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        table = pd.read_csv(io.BytesIO(response.content))
        row = table[(table["Country/Region"] == COUNTRY) & (table["Province/State"].isna())]
        total = row.iloc[:, 4:].T.iloc[:, 0].astype(float)
        total.index = pd.to_datetime(total.index, format="%m/%d/%y")
        daily = total.diff().loc[START:END]
        daily.rename("Cases").rename_axis("Date").to_csv(CACHE_FILE)
    series = pd.read_csv(CACHE_FILE, parse_dates=["Date"]).set_index("Date")["Cases"]
    series.index.freq = "D"
    return series


def signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log10(1.0 + np.abs(values))


def inverse_signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * (10.0 ** np.abs(values) - 1.0)


class SemiSyntheticGenerator:
    # Еталонний ряд з відомою істиною: STL-тренд і тижнева хвиля реального ряду + бутстреп залишків
    def __init__(self, series: pd.Series):
        values = np.clip(series.to_numpy(dtype=float), 0.0, None)
        logged = pd.Series(signed_log(values), index=series.index)
        weekly = logged.rolling(15, center=True, min_periods=5).median()
        spread = (logged - weekly).abs()
        logged = logged.where(spread < 0.8, weekly)
        parts = STL(logged, period=7, seasonal=13, robust=True).fit()
        self.base = (parts.trend + parts.seasonal).to_numpy()
        resid = parts.resid.to_numpy()
        sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        self.pool = resid[np.abs(resid) < 2.5 * sigma]
        self.index = series.index

    def clean(self, rng: np.random.Generator) -> np.ndarray:
        noisy = self.base + rng.choice(self.pool, len(self.base))
        return np.round(inverse_signed_log(noisy))

    def corrupt(self, seed: int, share: float = 0.05, grouped: bool = False) -> tuple:
        rng = np.random.default_rng(seed)
        clean = self.clean(rng)
        dirty = clean.copy()
        kinds = np.full(len(clean), "", dtype=object)
        total = int(round(share * len(clean)))
        placed = 0
        while placed < total:
            length = int(rng.integers(2, 5)) if grouped else 1
            start = int(rng.integers(0, len(clean) - length))
            if any(kinds[max(start - 1, 0):start + length + 1]):
                continue
            kind = str(rng.choice(ERROR_TYPES))
            for i in range(start, start + length):
                if kind == "сплеск":
                    dirty[i] = clean[i] * rng.uniform(3.0, 10.0)
                elif kind == "заниження":
                    dirty[i] = clean[i] * rng.uniform(0.03, 0.3)
                elif kind == "нуль":
                    dirty[i] = 0.0
                else:
                    dirty[i] = -clean[i] * rng.uniform(0.2, 3.0)
                kinds[i] = kind
            placed += length
        return clean, np.round(dirty), kinds != "", kinds
