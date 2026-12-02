import os
import random
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers

CLASS_APPROX = "Апроксимація"
CLASS_STAT = "Статистичне навчання"
CLASS_DEEP = "Глибинне навчання"
CLASS_BASE = "Еталон"


def set_reproducibility(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

class BaseModel:
    name = "Base"
    model_class = CLASS_BASE
    info = ""

    def fit(self, y: np.ndarray, train_end: int, val_end: int):
        self._store_validation(y, train_end, val_end)
        return self

    def _store_validation(self, y: np.ndarray, train_end: int, val_end: int, h: int = 20):
        self.val_pred = self.forecast(y[:val_end], np.arange(train_end, val_end), h)

    def forecast(self, y: np.ndarray, origins: np.ndarray, h: int) -> np.ndarray:
        raise NotImplementedError


def _validation_rmse(model: BaseModel, y: np.ndarray, train_end: int, val_end: int, h: int = 20) -> float:
    origins = np.arange(train_end, val_end - h + 1)
    pred = model.forecast(y[:val_end], origins, h)
    true = np.array([y[o:o + h] for o in origins])
    rmse_1 = np.sqrt(np.mean((pred[:, 0] - true[:, 0]) ** 2))
    rmse_h = np.sqrt(np.mean((pred - true) ** 2))
    return float(0.5 * (rmse_1 + rmse_h))


class NaiveModel(BaseModel):
    name = "Naive (Random Walk)"

    def forecast(self, y, origins, h):
        return np.array([np.full(h, y[o - 1]) for o in origins])


# ============================ КЛАС 1: АПРОКСИМАЦІЯ ===================================
class GlobalPolynomialModel(BaseModel):
    name = "МНК-поліном (глобальний)"
    model_class = CLASS_APPROX

    def __init__(self, degree: int = 2):
        self.degree = degree

    def fit(self, y, train_end, val_end):
        scores = {}
        for degree in (1, 2, 3, 4, 5):
            self.degree = degree
            scores[degree] = _validation_rmse(self, y, train_end, val_end)
        self.degree = min(scores, key=scores.get)
        self.info = f"степінь = {self.degree}"
        self._store_validation(y, train_end, val_end)
        return self

    def forecast(self, y, origins, h):
        out = []
        for o in origins:
            t = np.arange(o, dtype=float) / o
            coef = np.polynomial.polynomial.polyfit(t, y[:o], self.degree)
            t_fut = np.arange(o, o + h, dtype=float) / o
            out.append(np.polynomial.polynomial.polyval(t_fut, coef))
        return np.array(out)


class LocalPolynomialModel(BaseModel):
    name = "МНК-поліном (ковзний)"
    model_class = CLASS_APPROX

    def __init__(self, window: int = 60, degree: int = 1, damping: float = 0.9):
        self.window, self.degree, self.damping = window, degree, damping

    def fit(self, y, train_end, val_end):
        scores = {}
        for window in (10, 20, 40, 60, 120):
            for degree in (1, 2):
                for damping in (0.5, 0.8, 0.95):
                    self.window, self.degree, self.damping = window, degree, damping
                    scores[(window, degree, damping)] = _validation_rmse(self, y, train_end, val_end)
        self.window, self.degree, self.damping = min(scores, key=scores.get)
        self.info = f"W = {self.window}, степінь = {self.degree}, φ = {self.damping}"
        self._store_validation(y, train_end, val_end)
        return self

    def forecast(self, y, origins, h):
        t = np.arange(-self.window + 1, 1, dtype=float)
        A = np.vander(t, self.degree + 1, increasing=True)
        pinv = np.linalg.pinv(A)
        steps = np.arange(1, h + 1, dtype=float)
        # демпфований горизонт: сума геометричної прогресії замість лінійного зростання
        damped = np.cumsum(self.damping ** steps)
        out = []
        for o in origins:
            coef = pinv @ y[o - self.window:o]
            delta = sum(coef[k] * damped ** k for k in range(1, self.degree + 1))
            out.append(y[o - 1] + delta)
        return np.array(out)


class HarmonicRegressionModel(BaseModel):
    name = "Тренд + гармоніки Фур'є"
    model_class = CLASS_APPROX

    def __init__(self, harmonics: int = 2, decay: float = 0.9, period: float = 261.0):
        self.harmonics, self.decay, self.period = harmonics, decay, period

    def _design(self, t):
        cols = [np.ones_like(t), t / 1000.0]
        for k in range(1, self.harmonics + 1):
            w = 2 * np.pi * k * t / self.period
            cols += [np.sin(w), np.cos(w)]
        return np.column_stack(cols)

    def fit(self, y, train_end, val_end):
        scores = {}
        for harmonics in (1, 2, 3, 4):
            for decay in (0.9, 0.97, 0.995):
                self.harmonics, self.decay = harmonics, decay
                scores[(harmonics, decay)] = _validation_rmse(self, y, train_end, val_end)
        self.harmonics, self.decay = min(scores, key=scores.get)
        self.info = f"гармонік = {self.harmonics}, ρ = {self.decay}"
        self._store_validation(y, train_end, val_end)
        return self

    def forecast(self, y, origins, h):
        out = []
        for o in origins:
            t = np.arange(o, dtype=float)
            X = self._design(t)
            beta = np.linalg.lstsq(X, y[:o], rcond=None)[0]
            last_resid = y[o - 1] - X[-1] @ beta
            future = self._design(np.arange(o, o + h, dtype=float)) @ beta
            out.append(future + last_resid * self.decay ** np.arange(1, h + 1))
        return np.array(out)


# ======================== КЛАС 2: СТАТИСТИЧНЕ НАВЧАННЯ ===============================
class DampedHoltModel(BaseModel):
    name = "Holt (демпфований тренд)"
    model_class = CLASS_STAT

    def __init__(self):
        self.params = np.array([0.8, 0.1, 0.9])

    @staticmethod
    def _smooth(y, alpha, beta, phi):
        level = np.empty(len(y))
        trend = np.empty(len(y))
        level[0], trend[0] = y[0], 0.0
        for i in range(1, len(y)):
            level[i] = alpha * y[i] + (1 - alpha) * (level[i - 1] + phi * trend[i - 1])
            trend[i] = beta * (level[i] - level[i - 1]) + (1 - beta) * phi * trend[i - 1]
        return level, trend

    def _estimate(self, data):
        def sse(p):
            level, trend = self._smooth(data, *p)
            return float(np.sum((data[1:] - level[:-1] - p[2] * trend[:-1]) ** 2))

        bounds = [(0.01, 1.0), (0.0, 1.0), (0.5, 0.99)]
        return minimize(sse, np.array([0.8, 0.1, 0.9]), bounds=bounds, method="L-BFGS-B").x

    def fit(self, y, train_end, val_end):
        self.params = self._estimate(y[:train_end])
        self._store_validation(y, train_end, val_end)
        self.params = self._estimate(y[:val_end])
        self.info = "α = {:.3f}, β = {:.3f}, φ = {:.3f}".format(*self.params)
        return self

    def forecast(self, y, origins, h):
        alpha, beta, phi = self.params
        level, trend = self._smooth(y, alpha, beta, phi)
        damped = np.cumsum(phi ** np.arange(1, h + 1))
        return np.array([level[o - 1] + damped * trend[o - 1] for o in origins])


class ArimaModel(BaseModel):
    name = "ARIMA"
    model_class = CLASS_STAT

    def fit(self, y, train_end, val_end):
        best = None
        for p in range(0, 4):
            for q in range(0, 4):
                res = ARIMA(y[:train_end], order=(p, 1, q), trend="t").fit()
                if best is None or res.aic < best[0]:
                    best = (res.aic, (p, 1, q), res)
        _, order, self.result = best
        self._store_validation(y, train_end, val_end)
        self.result = ARIMA(y[:val_end], order=order, trend="t").fit()
        self.name = f"ARIMA{order}".replace(" ", "")
        self.info = f"AIC = {best[0]:.1f}"
        return self

    def forecast(self, y, origins, h):
        return np.array([self.result.apply(y[:o]).forecast(h) for o in origins])


class LagRegressionModel(BaseModel):

    def __init__(self, window: int = 20):
        self.window = window

    def _features(self, windows: np.ndarray) -> np.ndarray:
        extra = np.column_stack([
            windows[:, -5:].mean(axis=1),
            windows.mean(axis=1),
            windows.std(axis=1),
        ])
        return np.hstack([windows, extra])

    def _dataset(self, y, end):
        r = np.diff(np.log(y[:end]))
        X = np.array([r[i - self.window:i] for i in range(self.window, len(r))])
        return X, r[self.window:]

    def _predict_step(self, windows):
        raise NotImplementedError

    def forecast(self, y, origins, h):
        r = np.diff(np.log(y))
        windows = np.array([r[o - 1 - self.window:o - 1] for o in origins])
        level = np.log(y[origins - 1])
        out = np.empty((len(origins), h))
        for step in range(h):
            nxt = self._predict_step(windows)
            level = level + nxt
            out[:, step] = np.exp(level)
            windows = np.column_stack([windows[:, 1:], nxt])
        return out


class RidgeModel(LagRegressionModel):
    name = "Ridge-регресія (лаги)"
    model_class = CLASS_STAT

    def _fit_on(self, y, end, alpha):
        X, target = self._dataset(y, end)
        self.scaler = StandardScaler().fit(self._features(X))
        self.y_std = target.std()
        self.reg = Ridge(alpha=alpha).fit(self.scaler.transform(self._features(X)), target / self.y_std)

    def _predict_step(self, windows):
        return self.reg.predict(self.scaler.transform(self._features(windows))) * self.y_std

    def fit(self, y, train_end, val_end):
        scores = {}
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            self._fit_on(y, train_end, alpha)
            scores[alpha] = _validation_rmse(self, y, train_end, val_end)
        alpha = min(scores, key=scores.get)
        self._fit_on(y, train_end, alpha)
        self._store_validation(y, train_end, val_end)
        self._fit_on(y, val_end, alpha)
        self.info = f"λ = {alpha:g}"
        return self


class RandomForestModel(LagRegressionModel):
    name = "Random Forest (лаги)"
    model_class = CLASS_STAT

    def _fit_on(self, y, end, depth):
        X, target = self._dataset(y, end)
        self.reg = RandomForestRegressor(
            n_estimators=150, max_depth=depth, min_samples_leaf=10, max_features=0.5, random_state=42, n_jobs=1
        ).fit(self._features(X), target)

    def _predict_step(self, windows):
        return self.reg.predict(self._features(windows))

    def fit(self, y, train_end, val_end):
        scores = {}
        for depth in (2, 4, 6):
            self._fit_on(y, train_end, depth)
            scores[depth] = _validation_rmse(self, y, train_end, val_end)
        depth = min(scores, key=scores.get)
        self._fit_on(y, train_end, depth)
        self._store_validation(y, train_end, val_end)
        self._fit_on(y, val_end, depth)
        self.info = f"150 дерев, глибина = {depth}"
        return self


# ========================== КЛАС 3: ГЛИБИННЕ НАВЧАННЯ ================================
def build_network(kind: str, window: int) -> tf.keras.Model:
    inp = layers.Input(shape=(window, 1))
    if kind == "MLP":
        x = layers.Flatten()(inp)
        x = layers.Dense(32, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(16, activation="relu")(x)
    elif kind == "1D-CNN":
        x = layers.Conv1D(16, 3, padding="causal", activation="relu")(inp)
        x = layers.Conv1D(8, 3, padding="causal", activation="relu")(x)
        x = layers.Flatten()(x)
        x = layers.Dense(16, activation="relu")(x)
    elif kind == "LSTM":
        x = layers.LSTM(24)(inp)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(12, activation="relu")(x)
    else:
        raise ValueError(f"Невідомий тип мережі: {kind}")
    out = layers.Dense(1)(x)
    model = models.Model(inp, out, name=kind.replace("-", "_"))
    model.compile(optimizer=optimizers.Adam(learning_rate=0.001), loss=tf.keras.losses.Huber(delta=1.0))
    return model


class NeuralModel(LagRegressionModel):
    model_class = CLASS_DEEP

    def __init__(self, kind: str, window: int = 20, max_epochs: int = 80):
        super().__init__(window)
        self.kind = kind
        self.name = kind
        self.max_epochs = max_epochs

    def _tensors(self, y, end):
        X, target = self._dataset(y, end)
        return ((X - self.mu) / self.sigma)[..., None], (target - self.mu) / self.sigma

    def fit(self, y, train_end, val_end):
        r_train = np.diff(np.log(y[:train_end]))
        self.mu, self.sigma = r_train.mean(), r_train.std()

        # Фаза 1: добір кількості епох на Validation (EarlyStopping)
        set_reproducibility(42)
        X_all, y_all = self._tensors(y, val_end)
        n_train = train_end - 1 - self.window
        probe = build_network(self.kind, self.window)
        hist = probe.fit(
            X_all[:n_train], y_all[:n_train],
            validation_data=(X_all[n_train:], y_all[n_train:]),
            epochs=self.max_epochs, batch_size=32, verbose=0,
            callbacks=[callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)],
        )
        self.history = hist.history
        self.active = probe
        self._store_validation(y, train_end, val_end)
        best_epochs = int(np.argmin(hist.history["val_loss"])) + 1

        # Фаза 2: перенавчання на Train + Validation із знайденою кількістю епох
        set_reproducibility(42)
        self.net = build_network(self.kind, self.window)
        self.net.fit(X_all, y_all, epochs=best_epochs, batch_size=32, verbose=0)
        self.active = self.net
        self.info = f"параметрів = {self.net.count_params()}, епох = {best_epochs}"
        return self

    def _predict_step(self, windows):
        X = ((windows - self.mu) / self.sigma)[..., None].astype(np.float32)
        pred = self.active(X, training=False).numpy().ravel()
        return pred * self.sigma + self.mu


def build_model_pool() -> list:
    return [
        NaiveModel(),
        GlobalPolynomialModel(),
        LocalPolynomialModel(),
        HarmonicRegressionModel(),
        DampedHoltModel(),
        ArimaModel(),
        RidgeModel(),
        RandomForestModel(),
        NeuralModel("MLP"),
        NeuralModel("1D-CNN"),
        NeuralModel("LSTM"),
    ]
