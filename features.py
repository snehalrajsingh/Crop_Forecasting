
"""
Leakage-safe feature construction.

Row t describes information available at the END of day t.
The target is the observed price on day t+1.

Rules:
- Target prices are never imputed.
- Predictor price lags use causal forward filling only.
- Weather and neighbour features use day t and earlier.
- Calendar features describe the target day and are known in advance.
- Missing predictors do NOT cause rows to be deleted here.
- Model-specific eligibility is handled later during training.
"""

import numpy as np
import pandas as pd
import config


FEATURE_SETS = {
    "A_lags_only": (),
    "B_calendar": ("calendar",),
    "C_calendar_weather": ("calendar", "weather"),
    "D_calendar_neighbours": ("calendar", "neighbours"),
    "E_full": ("calendar", "weather", "neighbours"),
}


def to_wide(panel, col):
    """Convert long market data into a date-by-market matrix."""
    return (
        panel.pivot(
            index="date",
            columns="market",
            values=col
        )
        .sort_index()
    )


def make_xy(
    market,
    groups,
    price_w,
    rain_w,
    temp_w,
    neighbours
):
    """
    Return:
        X: all feature rows, including rows with missing predictors
        y: observed next-day target price; missing targets remain NaN
        target_dates: date corresponding to each target

    No rows are removed based on predictor or target missingness.
    """

    if market not in price_w.columns:
        raise KeyError(
            f"Market '{market}' not found in price matrix."
        )

    p = price_w[market]

    # Causal predictor filling: only previously observed prices.
    p_features = p.ffill(
        limit=config.MAX_IMPUTE_GAP_DAYS
    )

    idx = p.index

    cols = {
        f"price_lag{k}": p_features.shift(k)
        for k in range(config.PRICE_LAGS)
    }

    target_dates = pd.Series(
        idx + pd.Timedelta(days=1),
        index=idx
    )

    # Calendar features are based on the target date.
    if "calendar" in groups:
        next_day = idx + pd.Timedelta(days=1)

        calendar_features = [
            ("month", np.asarray(next_day.month), 12),
            ("dow", np.asarray(next_day.dayofweek), 7),
            ("doy", np.asarray(next_day.dayofyear), 365.25),
        ]

        for name, values, period in calendar_features:
            cols[f"{name}_sin"] = pd.Series(
                np.sin(2 * np.pi * values / period),
                index=idx
            )

            cols[f"{name}_cos"] = pd.Series(
                np.cos(2 * np.pi * values / period),
                index=idx
            )

    # Weather features use only current and previous days.
    if "weather" in groups:
        for k in range(config.WEATHER_LAGS):

            if market in rain_w.columns:
                cols[f"rain_lag{k}"] = rain_w[market].shift(k)
            else:
                cols[f"rain_lag{k}"] = np.nan

            if market in temp_w.columns:
                cols[f"temp_lag{k}"] = temp_w[market].shift(k)
            else:
                cols[f"temp_lag{k}"] = np.nan

    # Neighbour features: generate EVERY requested lag.
    if "neighbours" in groups:
        market_neighbours = neighbours.get(market, [])

        for j, neighbour in enumerate(market_neighbours):

            if neighbour not in price_w.columns:
                # Keep the expected feature columns even if
                # a neighbour is absent from the price matrix.
                for k in range(config.NEIGHBOUR_LAGS):
                    cols[f"nb{j}_price_lag{k}"] = np.nan

                continue

            neighbour_features = price_w[neighbour].ffill(
                limit=config.MAX_IMPUTE_GAP_DAYS
            )

            for k in range(config.NEIGHBOUR_LAGS):
                cols[f"nb{j}_price_lag{k}"] = (
                    neighbour_features.shift(k)
                )

    X = pd.DataFrame(cols, index=idx)

    # Infinite predictors are treated as missing, never as valid values.
    X = X.replace([np.inf, -np.inf], np.nan)

    # The target is the actual next-day observed price.
    # No forward fill, interpolation, or other target imputation.
    y = p.shift(-1)
    y = y.replace([np.inf, -np.inf], np.nan)

    # IMPORTANT:
    # Do not filter rows here.
    # Stage 9 applies eligibility separately for each market
    # and feature set.
    return X, y, target_dates


# Feature group prefixes used by numbered pipeline stages.
GROUP_PREFIXES = {
    "price": ("price_lag",),
    "calendar": ("month_", "dow_", "doy_"),
    "weather": ("rain_lag", "temp_lag"),
    "neighbours": ("nb",),
}


def columns_for(groups, columns):
    """Return feature columns belonging to a requested feature set."""

    prefixes = GROUP_PREFIXES["price"]

    for group in groups:
        if group not in GROUP_PREFIXES:
            raise ValueError(
                f"Unknown feature group: {group}"
            )

        prefixes += GROUP_PREFIXES[group]

    return [
        col for col in columns
        if col.startswith(prefixes)
    ]
