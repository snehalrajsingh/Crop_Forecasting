
"""
STAGE 6 - Exploratory data analysis on the master dataset.

Preserves every market in the forecasting universe.
Missing target prices are never imputed.
Outputs:
    reports/eda/summary_stats.csv
    reports/eda/market_price_correlation.csv
    reports/eda/price_timeseries.png
    reports/eda/seasonality_monthly_price.png
    reports/eda/weather_lag_correlation.png
    reports/eda/market_price_correlation.png
    reports/eda/missing_target_fraction.png
    reports/eda/weather_lag_sample_counts.csv
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy import stats
import config


OUT = config.REPORTS_DIR / "eda"


def safe_skew(series):
    values = series.dropna()

    if len(values) < 3 or values.nunique() < 2:
        return np.nan

    return float(stats.skew(values))


def safe_kurtosis(series):
    values = series.dropna()

    if len(values) < 4 or values.nunique() < 2:
        return np.nan

    return float(stats.kurtosis(values, fisher=False))


def safe_jarque_bera(series):
    values = series.dropna()

    if len(values) < 8 or values.nunique() < 2:
        return np.nan, np.nan

    result = stats.jarque_bera(values)

    return float(result.statistic), float(result.pvalue)


def safe_correlation(x, y, min_samples=10):
    pair = pd.concat([x, y], axis=1).dropna()

    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()

    if len(pair) < min_samples:
        return np.nan, len(pair)

    if pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return np.nan, len(pair)

    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1])), len(pair)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        config.PROCESSED_DIR / "master_dataset.csv",
        parse_dates=["date"]
    )

    required = [
        "market", "date", "price",
        "rainfall_mm", "temp_c"
    ]

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Master dataset missing required columns: {missing_columns}"
        )

    df["market"] = df["market"].astype(str).str.strip()

    # Keep all markets present in the master dataset.
    markets = sorted(df["market"].dropna().unique())

    # Infinite values are invalid observations, not usable prices.
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["price"] = df["price"].replace([np.inf, -np.inf], np.nan)

    df["rainfall_mm"] = pd.to_numeric(
        df["rainfall_mm"], errors="coerce"
    )
    df["temp_c"] = pd.to_numeric(
        df["temp_c"], errors="coerce"
    )

    # ---------------------------------------------------------
    # 1. Market-level summary statistics
    # ---------------------------------------------------------

    rows = []

    for market in markets:
        g = df[df["market"] == market].sort_values("date")

        original_price = g["price"]
        observed_price = original_price.dropna()

        jb, jbp = safe_jarque_bera(observed_price)

        mean_price = observed_price.mean()
        std_price = observed_price.std()

        cv = (
            100 * std_price / mean_price
            if pd.notna(mean_price) and mean_price != 0
            else np.nan
        )

        rows.append({
            "market": market,
            "n_calendar_days": int(len(g)),
            "n_observed_price_days": int(original_price.notna().sum()),
            "n_missing_price_days": int(original_price.isna().sum()),
            "mean": mean_price,
            "median": observed_price.median(),
            "max": observed_price.max(),
            "min": observed_price.min(),
            "std": std_price,
            "skewness": safe_skew(observed_price),
            "kurtosis": safe_kurtosis(observed_price),
            "cv_pct": cv,
            "jarque_bera": jb,
            "jb_p_value": jbp,
            "pct_missing_target_days": (
                100 * original_price.isna().mean()
                if len(g) else np.nan
            ),
            "market_has_observed_prices": bool(len(observed_price) > 0)
        })

    summ = pd.DataFrame(rows)

    summ.to_csv(
        OUT / "summary_stats.csv",
        index=False
    )

    # ---------------------------------------------------------
    # 2. Price correlation between markets
    # ---------------------------------------------------------

    wide = df.pivot(
        index="date",
        columns="market",
        values="price"
    ).reindex(columns=markets)

    correlation = wide.corr(min_periods=10)

    correlation.to_csv(
        OUT / "market_price_correlation.csv"
    )

    # ---------------------------------------------------------
    # 3. Daily price time series
    # ---------------------------------------------------------

    k = max(1, int(np.ceil(len(markets) / 3)))

    fig, axs = plt.subplots(
        k, 3,
        figsize=(15, 3 * k),
        squeeze=False,
        sharex=True
    )

    for ax, market in zip(axs.ravel(), markets):
        ax.plot(
            wide.index,
            wide[market],
            lw=0.6
        )

        ax.set_title(market)
        ax.set_ylabel("Rs/quintal")

    for ax in axs.ravel()[len(markets):]:
        ax.set_visible(False)

    fig.suptitle("Daily observed modal price by market")
    fig.tight_layout()

    fig.savefig(
        OUT / "price_timeseries.png",
        dpi=110
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 4. Monthly seasonality
    # ---------------------------------------------------------

    df["month"] = df["date"].dt.month

    seasonal = (
        df.groupby(["market", "month"])["price"]
        .mean()
        .unstack("market")
        .reindex(index=range(1, 13), columns=markets)
    )

    overall_mean = seasonal.mean(axis=0)

    # Avoid dividing by zero or by a missing market mean.
    seasonal_index = seasonal.divide(
        overall_mean.where(overall_mean != 0)
    )

    seasonal_index.plot(
        figsize=(10, 5),
        marker="o"
    )

    plt.axhline(1, color="grey", lw=0.8)
    plt.ylabel("Monthly mean / overall mean")
    plt.xlabel("Month")
    plt.title("Monthly price seasonality by market")

    plt.tight_layout()

    plt.savefig(
        OUT / "seasonality_monthly_price.png",
        dpi=110
    )

    plt.close()

    # ---------------------------------------------------------
    # 5. Weather vs price deviation
    # ---------------------------------------------------------

    correlations = {}
    sample_counts = {}

    for market in markets:
        g = (
            df[df["market"] == market]
            .sort_values("date")
            .set_index("date")
        )

        # Rolling calculation is over the daily calendar.
        rolling_mean = g["price"].rolling(
            window=30,
            min_periods=10
        ).mean()

        price_deviation = g["price"] - rolling_mean

        market_corr = []
        market_counts = []

        for lag in range(11):
            rainfall_lagged = g["rainfall_mm"].shift(lag)

            corr, count = safe_correlation(
                price_deviation,
                rainfall_lagged,
                min_samples=10
            )

            market_corr.append(corr)
            market_counts.append(count)

        correlations[market] = market_corr
        sample_counts[market] = market_counts

    lagcorr = pd.DataFrame(
        correlations,
        index=range(11)
    )

    lag_counts = pd.DataFrame(
        sample_counts,
        index=range(11)
    )

    lagcorr.index.name = "rainfall_lag_days"
    lag_counts.index.name = "rainfall_lag_days"

    lagcorr.to_csv(
        OUT / "weather_lag_correlation.csv"
    )

    lag_counts.to_csv(
        OUT / "weather_lag_sample_counts.csv"
    )

    # Equal-market average: each market contributes one value
    # when its correlation is calculable.
    mean_lag_corr = lagcorr.mean(axis=1)

    mean_lag_corr.plot(
        kind="bar",
        figsize=(7, 4)
    )

    plt.xlabel("Rainfall lag (days)")
    plt.ylabel("Mean correlation across markets")
    plt.title("Price deviation vs lagged rainfall")

    plt.tight_layout()

    plt.savefig(
        OUT / "weather_lag_correlation.png",
        dpi=110
    )

    plt.close()

    # ---------------------------------------------------------
    # 6. Price correlation heatmap
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 7))

    im = ax.imshow(
        correlation.values,
        vmin=-1,
        vmax=1,
        cmap="RdBu_r"
    )

    ax.set_xticks(range(len(markets)))
    ax.set_xticklabels(
        markets,
        rotation=60,
        ha="right"
    )

    ax.set_yticks(range(len(markets)))
    ax.set_yticklabels(markets)

    fig.colorbar(im, ax=ax)
    ax.set_title("Price correlation between markets")

    fig.tight_layout()

    fig.savefig(
        OUT / "market_price_correlation.png",
        dpi=110
    )

    plt.close(fig)

    # ---------------------------------------------------------
    # 7. Missing target price coverage
    # ---------------------------------------------------------

    (
        summ.set_index("market")["pct_missing_target_days"]
        .reindex(markets)
        .plot(
            kind="bar",
            figsize=(9, 4)
        )
    )

    plt.ylabel("% of calendar days without observed target")
    plt.title("Missing observed price days per market")

    plt.tight_layout()

    plt.savefig(
        OUT / "missing_target_fraction.png",
        dpi=110
    )

    plt.close()

    # ---------------------------------------------------------
    # 8. Console summary
    # ---------------------------------------------------------

    print("\nMARKET-LEVEL PRICE SUMMARY")

    print(
        summ[
            [
                "market",
                "n_observed_price_days",
                "mean",
                "std",
                "cv_pct",
                "skewness",
                "pct_missing_target_days"
            ]
        ].round(2).to_string(index=False)
    )

    print("\nMARKETS WITH NO OBSERVED PRICE:")
    print(
        summ.loc[
            ~summ["market_has_observed_prices"],
            "market"
        ].tolist()
    )

    print(f"\nMarkets represented: {len(markets)}")
    print(f"Master rows analysed: {len(df)}")
    print(f"EDA outputs written to: {OUT}")


if __name__ == "__main__":
    main()
