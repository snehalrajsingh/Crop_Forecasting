"""Forecast metrics and a one-sided Diebold-Mariano test with HAC variance."""
import numpy as np
from scipy import stats


def metrics(y, p, mape_epsilon=1e-8):
    """ME/MAE/RMSE and MAPE. MAPE excludes zero/near-zero actuals and reports its n."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    if not len(y):
        return {"ME": np.nan, "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan,
                "n": 0, "n_mape": 0}
    e = y - p
    mape_valid = np.abs(y) > mape_epsilon
    mape = float(np.mean(np.abs(e[mape_valid] / y[mape_valid])) * 100) if mape_valid.any() else np.nan
    return {"ME": float(e.mean()), "MAE": float(np.abs(e).mean()),
            "RMSE": float(np.sqrt(np.mean(e ** 2))), "MAPE": mape,
            "n": int(len(y)), "n_mape": int(mape_valid.sum())}


def dm_test(y, p_new, p_base, h=1, hac_lags=None):
    """One-sided DM test for lower squared-error loss of p_new.

    Uses a Bartlett/Newey-West HAC estimate of the variance of the loss differential,
    then the Harvey-Leybourne-Newbold small-sample correction. For daily one-step
    forecasts, h=1. Automatic HAC lag is floor(4*(n/100)^(2/9)); override with hac_lags.
    Returns (statistic, one-sided p-value).
    """
    y, p_new, p_base = (np.asarray(a, float) for a in (y, p_new, p_base))
    valid = np.isfinite(y) & np.isfinite(p_new) & np.isfinite(p_base)
    d = (y[valid] - p_new[valid]) ** 2 - (y[valid] - p_base[valid]) ** 2
    n = len(d)
    if n < 3 or not np.isfinite(d).all():
        return float("nan"), float("nan")
    dbar = float(d.mean())
    if np.isclose(np.var(d), 0.0):
        return (0.0, 0.5) if np.isclose(dbar, 0.0) else (float(np.sign(dbar) * np.inf), 0.0 if dbar < 0 else 1.0)

    L = int(np.floor(4 * (n / 100.0) ** (2 / 9))) if hac_lags is None else int(hac_lags)
    L = max(0, min(L, n - 1))
    u = d - dbar
    long_run_var = float(np.dot(u, u) / n)
    for lag in range(1, L + 1):
        gamma = float(np.dot(u[lag:], u[:-lag]) / n)
        weight = 1.0 - lag / (L + 1.0)
        long_run_var += 2.0 * weight * gamma
    if long_run_var <= 0 or not np.isfinite(long_run_var):
        return float("nan"), float("nan")
    stat = dbar / np.sqrt(long_run_var / n)
    # HLN correction for h-step forecasts.
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= correction
    return float(stat), float(stats.t.cdf(stat, df=n - 1))
