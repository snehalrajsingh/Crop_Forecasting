"""Step 3: leakage-safe feature construction.

Row t describes everything known at the END of day t; the target is the price on day t+1.
Calendar features describe the target day (they are known in advance). Weather and neighbour
features use only day t and earlier -- the actual weather/prices on day t+1 are NOT used.
"""
import numpy as np
import pandas as pd
import config

FEATURE_SETS = {
    "A_lags_only": (),                                         # closest to the base paper (5 price lags)
    "B_calendar": ("calendar",),
    "C_calendar_weather": ("calendar", "weather"),             # B + weather        -> weather ablation = C vs B
    "D_calendar_neighbours": ("calendar", "neighbours"),       # B + neighbours     -> spatial ablation = D vs B
    "E_full": ("calendar", "weather", "neighbours"),
}


def to_wide(panel, col):
    return panel.pivot(index="date", columns="market", values=col).sort_index()


def make_xy(market, groups, price_w, rain_w, temp_w, neighbours):
    """Return X (rows with complete features), y (price at t+1; NaN on the last row), target_dates."""
    # Keep target prices observed-only. For predictor lags, carry the last observed
    # price forward by at most MAX_IMPUTE_GAP_DAYS; never backfill from the future.
    p = price_w[market]
    p_features = p.ffill(limit=config.MAX_IMPUTE_GAP_DAYS)
    idx = p.index
    cols = {f"price_lag{k}": p_features.shift(k) for k in range(config.PRICE_LAGS)}
    target_dates = pd.Series(idx + pd.Timedelta(days=1), index=idx)

    if "calendar" in groups:
        nd = idx + pd.Timedelta(days=1)
        for name, val, period in (("month", np.asarray(nd.month), 12), ("dow", np.asarray(nd.dayofweek), 7),
                                  ("doy", np.asarray(nd.dayofyear), 365.25)):
            cols[f"{name}_sin"] = pd.Series(np.sin(2 * np.pi * val / period), index=idx)
            cols[f"{name}_cos"] = pd.Series(np.cos(2 * np.pi * val / period), index=idx)
    if "weather" in groups:
        for k in range(config.WEATHER_LAGS):
            cols[f"rain_lag{k}"] = rain_w[market].shift(k)
            cols[f"temp_lag{k}"] = temp_w[market].shift(k)
    if "neighbours" in groups:
        for j, n in enumerate(neighbours.get(market, [])):
            for k in range(config.NEIGHBOUR_LAGS):
                neighbour_features = price_w[n].ffill(limit=config.MAX_IMPUTE_GAP_DAYS)
            cols[f"nb{j}_price_lag{k}"] = neighbour_features.shift(k)

    X = pd.DataFrame(cols)
    y = p.shift(-1)  # observed next-day price only; missing targets remain NaN
    keep = X.notna().all(axis=1)
    return X[keep], y[keep], target_dates[keep]


# ---- column helpers used by the numbered stages (feature table holds ALL columns; each feature set selects a subset) ----
GROUP_PREFIXES = {"price": ("price_lag",), "calendar": ("month_", "dow_", "doy_"),
                  "weather": ("rain_lag", "temp_lag"), "neighbours": ("nb",)}


def columns_for(groups, columns):
    prefixes = GROUP_PREFIXES["price"]
    for g in groups:
        prefixes = prefixes + GROUP_PREFIXES[g]
    return [c for c in columns if c.startswith(prefixes)]
