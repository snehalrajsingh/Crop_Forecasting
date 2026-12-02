"""Step 4-5 models: GRNN (own implementation), tuned Random Forest, ARIMA wrapper, and the GRNN+RF stacked ensemble."""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
import config


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


class GRNN:
    """Generalised Regression Neural Network = Gaussian-kernel regression (Specht, 1991).
    Every training row is a pattern neuron; the prediction is the kernel-weighted average of training targets.
    bandwidth is relative: the Gaussian width is bandwidth * sqrt(n_features) on standardised inputs."""

    def __init__(self, bandwidth=0.3):
        self.bandwidth = bandwidth

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.Xs_ = (X - self.mu_) / self.sd_
        self.y_ = np.asarray(y, dtype=float)
        self.sigma_ = self.bandwidth * np.sqrt(X.shape[1])
        return self

    def predict(self, X, chunk=512):
        Q = (np.asarray(X, dtype=float) - self.mu_) / self.sd_
        sq_train = (self.Xs_ ** 2).sum(1)
        out = np.empty(len(Q))
        for s in range(0, len(Q), chunk):
            q = Q[s:s + chunk]
            d2 = np.maximum((q ** 2).sum(1)[:, None] + sq_train[None, :] - 2 * q @ self.Xs_.T, 0)
            w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * self.sigma_ ** 2))   # shift for numerical stability
            out[s:s + chunk] = (w @ self.y_) / w.sum(1)
        return out


def make_rf(params):
    return RandomForestRegressor(n_estimators=config.RF_ESTIMATORS, random_state=config.SEED, n_jobs=-1, **params)


def tune_grnn(Xfit, yfit, Xval, yval):
    scores = [(rmse(yval, GRNN(bw).fit(Xfit, yfit).predict(Xval)), bw) for bw in config.GRNN_BW_GRID]
    best = min(scores)
    return best[1], best[0]


def tune_rf(Xfit, yfit, Xval, yval):
    scores = []
    for params in config.RF_GRID:
        scores.append((rmse(yval, make_rf(params).fit(Xfit, yfit).predict(Xval)), params))
    best = min(scores, key=lambda s: s[0])
    return best[1], best[0]


class StackedGRNNRF:
    """Stacked ensemble. The meta-learner is trained ONLY on predictions the base models made on a later
    time block they were not trained on (out-of-sample), then base models are refit on all training data.
    Meta-learner = non-negative linear regression on [GRNN, RF] predictions."""

    def __init__(self, bandwidth, rf_params):
        self.bandwidth, self.rf_params = bandwidth, rf_params

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        n_val = max(int(len(X) * config.VAL_FRAC), 10)
        Xa, ya, Xb, yb = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
        g, r = GRNN(self.bandwidth).fit(Xa, ya), make_rf(self.rf_params).fit(Xa, ya)
        Z = np.column_stack([g.predict(Xb), r.predict(Xb)])
        self.meta_ = LinearRegression(positive=True).fit(Z, yb)
        self.grnn_ = GRNN(self.bandwidth).fit(X, y)
        self.rf_ = make_rf(self.rf_params).fit(X, y)
        self.weights_ = {"GRNN": float(self.meta_.coef_[0]), "RF": float(self.meta_.coef_[1]),
                         "intercept": float(self.meta_.intercept_)}
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.meta_.predict(np.column_stack([self.grnn_.predict(X), self.rf_.predict(X)]))


# ---------------- ARIMA baseline (needs statsmodels; NOT executable in the sandbox this was written in) ----------------
def arima_available():
    try:
        import statsmodels  # noqa: F401
        return True
    except ImportError:
        return False


def arima_one_step(price, last_train_date):
    """Fit ARIMA on prices up to last_train_date (order chosen by AIC), then return one-step-ahead predictions
    for every later date using the FIXED fitted parameters (no refitting). Index = the date being predicted."""
    from statsmodels.tsa.arima.model import ARIMA
    train = price[price.index <= last_train_date]
    best, best_aic = None, np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in config.ARIMA_GRID["p"]:
            for d in config.ARIMA_GRID["d"]:
                for q in config.ARIMA_GRID["q"]:
                    try:
                        res = ARIMA(train.values, order=(p, d, q)).fit()
                        if res.aic < best_aic:
                            best, best_aic, best_order = res, res.aic, (p, d, q)
                    except Exception:
                        continue
        if best is None:
            raise RuntimeError("No ARIMA order could be fitted")
        applied = best.apply(price.values)
        pred = applied.get_prediction(start=len(train)).predicted_mean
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
