"""Models: GRNN, tuned Random Forest, chronological stacking, and ARIMA baseline."""

import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

import config


def rmse(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.sqrt(np.mean((y - p) ** 2)))


class GRNN:
    """Generalized Regression Neural Network using Gaussian-kernel regression."""

    def __init__(self, bandwidth=0.3):
        self.bandwidth = bandwidth

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("Invalid GRNN training dimensions.")
        if len(X) == 0 or not np.isfinite(X).all():
            raise ValueError("Invalid GRNN training predictors.")
        if not np.isfinite(y).all():
            raise ValueError("Invalid GRNN training targets.")
        if self.bandwidth <= 0:
            raise ValueError("GRNN bandwidth must be positive.")

        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        self.Xs_ = (X - self.mu_) / self.sd_
        self.y_ = y
        self.sigma_ = self.bandwidth * np.sqrt(X.shape[1])
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X, chunk=512):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Invalid GRNN prediction dimensions.")
        if not np.isfinite(X).all():
            raise ValueError("GRNN prediction data contains non-finite values.")

        Q = (X - self.mu_) / self.sd_
        sq_train = (self.Xs_ ** 2).sum(axis=1)
        out = np.empty(len(Q))

        for s in range(0, len(Q), chunk):
            q = Q[s:s + chunk]
            d2 = np.maximum(
                (q ** 2).sum(axis=1)[:, None]
                + sq_train[None, :]
                - 2 * q @ self.Xs_.T,
                0
            )
            w = np.exp(
                -(d2 - d2.min(axis=1, keepdims=True))
                / (2 * self.sigma_ ** 2)
            )
            out[s:s + chunk] = (w @ self.y_) / w.sum(axis=1)
        return out


def make_rf(params):
    return RandomForestRegressor(
        n_estimators=config.RF_ESTIMATORS,
        random_state=config.SEED,
        n_jobs=-1,
        **params
    )


def tune_grnn(Xfit, yfit, Xval, yval):
    scores = [
        (rmse(yval, GRNN(bw).fit(Xfit, yfit).predict(Xval)), bw)
        for bw in config.GRNN_BW_GRID
    ]
    best = min(scores)
    return best[1], best[0]


def tune_rf(Xfit, yfit, Xval, yval):
    scores = []
    for params in config.RF_GRID:
        model = make_rf(params).fit(Xfit, yfit)
        scores.append((rmse(yval, model.predict(Xval)), params))
    best = min(scores, key=lambda s: s[0])
    return best[1], best[0]


class StackedGRNNRF:
    """
    Expanding-window chronological stack of GRNN, RF, ARIMA and persistence.

    ARIMA predictions supplied to fit() must be causal one-step predictions
    aligned to y. The meta-learner is a non-negative convex combination with
    weights summing to one and no intercept.
    """

    MIN_SAMPLES = 13
    MIN_INITIAL_BASE = 8
    MIN_META_ROWS = 5

    def __init__(self, bandwidth, rf_params):
        self.bandwidth = bandwidth
        self.rf_params = rf_params

    @staticmethod
    def _normalise_weights(predictions, target):
        from scipy.optimize import nnls

        weights, _ = nnls(predictions, target)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 1e-12:
            errors = np.sqrt(
                np.mean((predictions - target[:, None]) ** 2, axis=0)
            )
            weights = np.zeros(predictions.shape[1], dtype=float)
            weights[int(np.argmin(errors))] = 1.0
        else:
            weights = weights / total
        return weights

    def fit(self, X, y, naive=None, arima=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if naive is None:
            naive = np.zeros(len(y), dtype=float)
        naive = np.asarray(naive, dtype=float).reshape(-1)
        use_arima = arima is not None
        if use_arima:
            arima = np.asarray(arima, dtype=float).reshape(-1)

        expected = len(y)
        if (
            X.ndim != 2 or len(X) != expected or len(naive) != expected
            or (use_arima and len(arima) != expected)
        ):
            raise ValueError("Invalid stacking training dimensions.")
        if len(X) < self.MIN_SAMPLES:
            raise ValueError(
                f"Chronological stacking requires at least {self.MIN_SAMPLES} "
                f"observations; received {len(X)}."
            )
        arrays = [X, y, naive] + ([arima] if use_arima else [])
        if any(not np.isfinite(a).all() for a in arrays):
            raise ValueError("Stacking inputs contain non-finite values.")

        n = len(X)
        initial = max(self.MIN_INITIAL_BASE, int(np.ceil(0.40 * n)))
        initial = min(initial, n - self.MIN_META_ROWS)
        later_indices = np.arange(initial, n)
        n_folds = min(5, max(2, len(later_indices) // 3))
        blocks = [b for b in np.array_split(later_indices, n_folds) if len(b)]

        n_base_models = 3 if use_arima else 2
        oof = np.full((len(later_indices), n_base_models), np.nan)
        cursor = 0
        fold_sizes = []
        for block in blocks:
            block_start = int(block[0])
            fold_grnn = GRNN(self.bandwidth).fit(
                X[:block_start], y[:block_start]
            )
            fold_rf = make_rf(self.rf_params).fit(
                X[:block_start], y[:block_start]
            )
            predictions = [
                fold_grnn.predict(X[block]),
                fold_rf.predict(X[block]),
            ]
            if use_arima:
                predictions.append(arima[block])
            fold_pred = np.column_stack(predictions)
            if not np.isfinite(fold_pred).all():
                raise ValueError("Non-finite chronological OOF predictions.")
            end = cursor + len(block)
            oof[cursor:end] = fold_pred
            cursor = end
            fold_sizes.append({
                "base_samples": int(block_start),
                "meta_samples": int(len(block)),
            })

        if cursor != len(later_indices) or not np.isfinite(oof).all():
            raise RuntimeError("Chronological OOF predictions are incomplete.")

        y_meta = y[later_indices]
        meta_columns = [oof, naive[later_indices, None]]
        meta_X = np.column_stack(meta_columns)
        self.coef_ = self._normalise_weights(meta_X, y_meta)
        self.weights_ = {
            "GRNN": float(self.coef_[0]),
            "RF": float(self.coef_[1]),
        }
        if use_arima:
            self.weights_["ARIMA"] = float(self.coef_[2])
            self.weights_["Naive"] = float(self.coef_[3])
        else:
            self.weights_["Naive"] = float(self.coef_[2])
        self.weights_["intercept"] = 0.0

        self.grnn_ = GRNN(self.bandwidth).fit(X, y)
        self.rf_ = make_rf(self.rf_params).fit(X, y)
        self.uses_arima_ = use_arima
        self.n_training_samples_ = int(n)
        self.n_base_samples_ = int(initial)
        self.n_meta_samples_ = int(len(y_meta))
        self.n_features_in_ = int(X.shape[1])
        self.fold_sizes_ = fold_sizes
        return self

    def predict(self, X, naive=None, arima=None):
        X = np.asarray(X, dtype=float)
        if naive is None:
            naive = np.zeros(len(X), dtype=float)
        naive = np.asarray(naive, dtype=float).reshape(-1)
        if (
            X.ndim != 2 or X.shape[1] != self.n_features_in_
            or len(X) != len(naive)
        ):
            raise ValueError("Invalid stacking prediction dimensions.")
        if not np.isfinite(X).all() or not np.isfinite(naive).all():
            raise ValueError("Stacking prediction data contains non-finite values.")
        base = [
            self.grnn_.predict(X),
            self.rf_.predict(X),
        ]
        if self.uses_arima_:
            if arima is None:
                raise ValueError("ARIMA predictions are required by this fitted stack.")
            arima = np.asarray(arima, dtype=float).reshape(-1)
            if len(arima) != len(X) or not np.isfinite(arima).all():
                raise ValueError("Invalid or non-finite ARIMA predictions.")
            base.append(arima)
        base.append(naive)
        pred = np.column_stack(base) @ self.coef_
        if not np.isfinite(pred).all():
            raise ValueError("Stacking generated non-finite predictions.")
        return pred


# ---------------- ARIMA baseline ----------------

def arima_available():
    """Check the actual ARIMA class import, not merely the statsmodels package."""
    try:
        from statsmodels.tsa.arima.model import ARIMA  # noqa: F401
        return True
    except Exception:
        return False


def arima_one_step(price, last_train_date):
    """
    Fit ARIMA using prices up to last_train_date.
    Select order using AIC and generate later one-step predictions.
    """

    from statsmodels.tsa.arima.model import ARIMA

    train = price[price.index <= last_train_date]
    if len(train) < 10:
        raise RuntimeError(
            f"Insufficient ARIMA training observations: {len(train)}."
        )

    best = None
    best_aic = np.inf
    best_order = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in config.ARIMA_GRID["p"]:
            for d in config.ARIMA_GRID["d"]:
                for q in config.ARIMA_GRID["q"]:
                    try:
                        res = ARIMA(
                            train.values,
                            order=(p, d, q)
                        ).fit()
                        if res.aic < best_aic:
                            best = res
                            best_aic = res.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue

        if best is None:
            raise RuntimeError("No ARIMA order could be fitted.")

        applied = best.apply(price.values)
        pred = applied.get_prediction(
            start=len(train)
        ).predicted_mean

    return pd.Series(pred, index=price.index[len(train):]), best_order


class WeightedGRNNRF:
    """Validation-weighted GRNN + Random Forest ensemble."""

    def __init__(self, grnn_model, rf_model, weights):
        self.grnn_ = grnn_model
        self.rf_ = rf_model
        self.weights_ = weights

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        grnn_pred = self.grnn_.predict(X)
        rf_pred = self.rf_.predict(X)
        return (
            self.weights_["GRNN"] * grnn_pred
            + self.weights_["RF"] * rf_pred
        )
