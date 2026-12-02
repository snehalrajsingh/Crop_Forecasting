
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
    """
    Generalized Regression Neural Network using Gaussian-kernel regression.

    Each training row acts as a pattern neuron.
    """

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

            # Numerical stability through row-wise distance shifting.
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
        (
            rmse(
                yval,
                GRNN(bw).fit(Xfit, yfit).predict(Xval)
            ),
            bw
        )
        for bw in config.GRNN_BW_GRID
    ]

    best = min(scores)
    return best[1], best[0]


def tune_rf(Xfit, yfit, Xval, yval):
    scores = []

    for params in config.RF_GRID:
        model = make_rf(params).fit(Xfit, yfit)
        score = rmse(yval, model.predict(Xval))
        scores.append((score, params))

    best = min(scores, key=lambda s: s[0])
    return best[1], best[0]


class StackedGRNNRF:
    """
    Chronological GRNN + Random Forest stacking ensemble.

    1. Earlier observations train the base learners.
    2. A later unseen time block generates out-of-sample predictions.
    3. A non-negative linear regression learns the combination.
    4. Both base learners are refitted on all supplied observations.

    Input observations must be in chronological order.
    """

    def __init__(self, bandwidth, rf_params):
        self.bandwidth = bandwidth
        self.rf_params = rf_params

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y have different row counts.")

        if not np.isfinite(X).all():
            raise ValueError(
                "Stacking received missing or non-finite predictors."
            )

        if not np.isfinite(y).all():
            raise ValueError(
                "Stacking received missing or non-finite targets."
            )

        if len(X) < 30:
            raise ValueError(
                f"Stacking requires at least 30 observations; "
                f"received {len(X)}."
            )

        # Reserve a later chronological block for meta-learner training.
        n_meta = max(
            int(np.ceil(len(X) * config.VAL_FRAC)),
            10
        )

        # Preserve at least 20 earlier observations for base training.
        n_meta = min(n_meta, len(X) - 20)

        if n_meta < 10:
            raise ValueError(
                "Insufficient observations for chronological "
                "meta-learner training."
            )

        split = len(X) - n_meta

        X_base, y_base = X[:split], y[:split]
        X_meta, y_meta = X[split:], y[split:]

        # 1. Train base learners on earlier observations.
        base_grnn = GRNN(self.bandwidth).fit(X_base, y_base)
        base_rf = make_rf(self.rf_params).fit(X_base, y_base)

        # 2. Generate predictions on the later unseen block.
        grnn_oos = base_grnn.predict(X_meta)
        rf_oos = base_rf.predict(X_meta)

        meta_X = np.column_stack([grnn_oos, rf_oos])

        if not np.isfinite(meta_X).all():
            raise ValueError(
                "Non-finite out-of-sample base predictions."
            )

        # 3. Train the non-negative meta-learner.
        self.meta_ = LinearRegression(
            positive=True
        ).fit(meta_X, y_meta)

        self.weights_ = {
            "GRNN": float(self.meta_.coef_[0]),
            "RF": float(self.meta_.coef_[1]),
            "intercept": float(self.meta_.intercept_)
        }

        # 4. Refit both base learners on all supplied observations.
        self.grnn_ = GRNN(self.bandwidth).fit(X, y)
        self.rf_ = make_rf(self.rf_params).fit(X, y)

        self.n_training_samples_ = int(len(X))
        self.n_base_samples_ = int(len(X_base))
        self.n_meta_samples_ = int(len(X_meta))
        self.n_features_in_ = int(X.shape[1])

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("Prediction X must be two-dimensional.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Prediction feature count differs from training."
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Prediction data contains missing or non-finite values."
            )

        grnn_pred = self.grnn_.predict(X)
        rf_pred = self.rf_.predict(X)

        meta_X = np.column_stack([grnn_pred, rf_pred])
        predictions = self.meta_.predict(meta_X)

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Stacking generated non-finite predictions."
            )

        return predictions


# ---------------- ARIMA baseline ----------------

def arima_available():
    try:
        import statsmodels  # noqa: F401
        return True
    except ImportError:
        return False


def arima_one_step(price, last_train_date):
    """
    Fit ARIMA using prices up to last_train_date.
    Select order using AIC and generate later predictions
    using the fitted parameters.
    """

    from statsmodels.tsa.arima.model import ARIMA

    train = price[price.index <= last_train_date]

    best = None
    best_aic = np.inf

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

    return pd.Series(
        pred,
        index=price.index[len(train):]
    ), best_order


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
