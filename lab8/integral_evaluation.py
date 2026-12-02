import time
import numpy as np
import pandas as pd

from models_three_classes import CLASS_APPROX, CLASS_STAT, CLASS_DEEP, CLASS_BASE, build_model_pool

HORIZON = 20
ENSEMBLE_NAME = "Інтегрований ансамбль 3 класів"
CLASS_ENSEMBLE = "Ансамбль"

# Ваги критеріїв багатофакторної оцінки (усі критерії мінімізуються)
CRITERIA_WEIGHTS = {
    "RMSE_1": 0.25,
    "MAE_1": 0.15,
    "RMSE_H": 0.30,
    "DirErr_%": 0.20,
    "Time_s": 0.10,
}


def true_matrix(y: np.ndarray, origins: np.ndarray, h: int, end: int) -> np.ndarray:
    out = np.full((len(origins), h), np.nan)
    for i, o in enumerate(origins):
        part = y[o:min(o + h, end)]
        out[i, :len(part)] = part
    return out


def calculate_kpi(y: np.ndarray, origins: np.ndarray, pred: np.ndarray, end: int) -> dict:
    true = true_matrix(y, origins, pred.shape[1], end)
    err_1 = true[:, 0] - pred[:, 0]
    full = ~np.isnan(true[:, -1])
    err_h = true[full] - pred[full]

    last = y[origins - 1]
    d_true = np.sign(true[full, -1] - last[full])
    d_pred = np.sign(pred[full, -1] - last[full])
    d1_true = np.sign(true[:, 0] - last)
    d1_pred = np.sign(pred[:, 0] - last)

    def direction_accuracy(dt, dp):
        mask = dt != 0
        # нульовий прогноз зміни (Naive) прирівнюється до випадкового вгадування
        score = np.where(dp[mask] == 0, 0.5, (dt[mask] == dp[mask]).astype(float))
        return float(score.mean() * 100.0)

    dir_1 = direction_accuracy(d1_true, d1_pred)
    dir_h = direction_accuracy(d_true, d_pred)
    ss_res = np.sum(err_1 ** 2)
    ss_tot = np.sum((true[:, 0] - true[:, 0].mean()) ** 2)

    return {
        "RMSE_1": float(np.sqrt(np.mean(err_1 ** 2))),
        "MAE_1": float(np.mean(np.abs(err_1))),
        "MAPE_1_%": float(np.mean(np.abs(err_1 / true[:, 0])) * 100.0),
        "R2_1": float(1.0 - ss_res / ss_tot),
        "RMSE_H": float(np.sqrt(np.mean(err_h ** 2))),
        "DirAcc1_%": dir_1,
        "DirAccH_%": dir_h,
        "DirErr_%": 100.0 - 0.5 * (dir_1 + dir_h),
    }


def _normalized(table: pd.DataFrame, criteria: list) -> np.ndarray:
    f = table[criteria].to_numpy(dtype=float)
    return f / (1.1 * f.max(axis=0))


def integral_score(table: pd.DataFrame, weights: dict = CRITERIA_WEIGHTS) -> np.ndarray:
    criteria = list(weights)
    w = np.array([weights[c] for c in criteria])
    w = w / w.sum()
    return (w / (1.0 - _normalized(table, criteria))).sum(axis=1)


def weight_sensitivity(table: pd.DataFrame, n_trials: int = 5000, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f0 = _normalized(table, list(CRITERIA_WEIGHTS))
    w = rng.dirichlet(np.ones(f0.shape[1]), size=n_trials)
    scores = w @ (1.0 / (1.0 - f0)).T
    winners = np.argmin(scores, axis=1)
    return np.bincount(winners, minlength=len(table)) / n_trials * 100.0


def run_technology(y: np.ndarray, train_end: int, val_end: int, h: int = HORIZON, verbose: bool = True) -> dict:
    n = len(y)
    val_origins = np.arange(train_end, val_end)
    test_origins = np.arange(val_end, n)

    pool = build_model_pool()
    results, val_rows, test_rows = {}, [], []

    for model in pool:
        start = time.perf_counter()
        model.fit(y, train_end, val_end)
        test_pred = model.forecast(y, test_origins, h)
        elapsed = time.perf_counter() - start
        if verbose:
            print(f"[INFO] {model.model_class:<21} | {model.name:<26} | {elapsed:6.1f} с | {model.info}")

        results[model.name] = {"model": model, "val_pred": model.val_pred, "test_pred": test_pred}
        head = {"Модель": model.name, "Клас": model.model_class, "Time_s": elapsed}
        val_rows.append({**head, **calculate_kpi(y, val_origins, model.val_pred, val_end)})
        test_rows.append({**head, **calculate_kpi(y, test_origins, test_pred, n)})

    val_df = pd.DataFrame(val_rows)
    val_df["Integral"] = integral_score(val_df)

    # Формування ансамблю: у кожному класі обирається найкраща за Validation модель
    members = []
    for cls in (CLASS_APPROX, CLASS_STAT, CLASS_DEEP):
        part = val_df[val_df["Клас"] == cls]
        members.append(part.loc[part["Integral"].idxmin(), "Модель"])
    member_rows = val_df.set_index("Модель").loc[members]
    inv = 1.0 / (member_rows["RMSE_1"] * member_rows["RMSE_H"])
    ens_weights = (inv / inv.sum()).to_dict()

    ens = {
        key: sum(ens_weights[m] * results[m][key] for m in members)
        for key in ("val_pred", "test_pred")
    }
    results[ENSEMBLE_NAME] = {"model": None, **ens}
    ens_time = float(sum(r["Time_s"] for r in test_rows if r["Модель"] in members))
    test_rows.append({
        "Модель": ENSEMBLE_NAME, "Клас": CLASS_ENSEMBLE, "Time_s": ens_time,
        **calculate_kpi(y, test_origins, ens["test_pred"], n),
    })

    test_df = pd.DataFrame(test_rows)
    test_df["Integral"] = integral_score(test_df)
    test_df["Win_%"] = weight_sensitivity(test_df)
    # Факторний аналіз: та сама згортка без критерію обчислювальних витрат
    quality = {k: v for k, v in CRITERIA_WEIGHTS.items() if k != "Time_s"}
    test_df["Integral_Q"] = integral_score(test_df, quality)
    test_df["Ранг"] = test_df["Integral"].rank(method="min").astype(int)

    # Інтегрована оцінка класів: середнє та найкраще значення згортки
    class_df = (
        test_df[~test_df["Клас"].isin([CLASS_BASE, CLASS_ENSEMBLE])]
        .groupby("Клас", sort=False)
        .agg(Integral_best=("Integral", "min"), Integral_mean=("Integral", "mean"),
             RMSE_1_best=("RMSE_1", "min"), RMSE_H_best=("RMSE_H", "min"), Time_sum=("Time_s", "sum"))
        .reset_index()
    )

    return {
        "results": results,
        "val_df": val_df,
        "test_df": test_df,
        "class_df": class_df,
        "members": members,
        "ens_weights": ens_weights,
        "test_origins": test_origins,
    }


def extrapolate_future(y: np.ndarray, tech: dict, steps: int) -> dict:
    n = len(y)
    val_size = len(tech["results"][ENSEMBLE_NAME]["val_pred"])
    origin = np.array([n])
    forecasts = {}
    for name in tech["members"]:
        old = tech["results"][name]["model"]
        model = next(m for m in build_model_pool() if type(m) is type(old)
                     and getattr(m, "kind", None) == getattr(old, "kind", None))
        model.fit(y, n - val_size, n)
        forecasts[name] = model.forecast(y, origin, steps)[0]
    forecasts[ENSEMBLE_NAME] = sum(tech["ens_weights"][m] * forecasts[m] for m in tech["members"])
    return forecasts


def horizon_rmse(y: np.ndarray, tech: dict, steps: int) -> np.ndarray:
    pred = tech["results"][ENSEMBLE_NAME]["test_pred"]
    true = true_matrix(y, tech["test_origins"], pred.shape[1], len(y))
    rmse = np.sqrt(np.nanmean((true - pred) ** 2, axis=0))
    h = pred.shape[1]
    extra = rmse[-1] * np.sqrt(np.arange(h + 1, steps + 1) / h)
    return np.concatenate([rmse, extra])[:steps]
