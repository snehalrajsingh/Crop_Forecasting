"""STAGE 6 - Exploratory data analysis on the validated master dataset.
Outputs in reports/eda/: summary_stats.csv (Table-1 style, as in the base paper), market_price_correlation.csv and PNG figures."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import config

OUT = config.REPORTS_DIR / "eda"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(config.PROCESSED_DIR / "master_dataset.csv", parse_dates=["date"])
    markets = sorted(df["market"].unique())

    rows = []
    for m, g in df.groupby("market"):
        p = g["price"].dropna()
        jb, jbp = stats.jarque_bera(p) if len(p) >= 8 else (np.nan, np.nan)
        rows.append({"market": m, "n_calendar_days": len(g), "n_observed_price_days": int(p.notna().sum()),
                     "mean": p.mean(), "median": p.median(), "max": p.max(), "min": p.min(), "std": p.std(),
                     "skewness": stats.skew(p) if len(p) >= 3 else np.nan,
                     "kurtosis": stats.kurtosis(p, fisher=False) if len(p) >= 4 else np.nan,
                     "cv_pct": 100 * p.std() / p.mean() if p.mean() else np.nan,
                     "jarque_bera": jb, "jb_p_value": jbp,
                     "pct_missing_target_days": 100 * g["price"].isna().mean()})
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary_stats.csv", index=False)

    wide = df.pivot(index="date", columns="market", values="price")
    wide.corr().to_csv(OUT / "market_price_correlation.csv")

    k = int(np.ceil(len(markets) / 3))
    fig, axs = plt.subplots(k, 3, figsize=(15, 3 * k), squeeze=False, sharex=True)
    for ax, m in zip(axs.ravel(), markets):
        ax.plot(wide.index, wide[m], lw=0.6)
        ax.set_title(m)
        ax.set_ylabel("Rs/quintal")
    fig.suptitle("Daily modal price by market")
    fig.tight_layout(); fig.savefig(OUT / "price_timeseries.png", dpi=110); plt.close(fig)

    seas = df.assign(month=df["date"].dt.month).groupby(["market", "month"])["price"].mean().unstack(0)
    (seas / seas.mean()).plot(figsize=(9, 4.5), marker="o")
    plt.axhline(1, color="grey", lw=0.8); plt.ylabel("Monthly mean / overall mean"); plt.title("Seasonality of price")
    plt.tight_layout(); plt.savefig(OUT / "seasonality_monthly_price.png", dpi=110); plt.close()

    # weather vs price: correlation of price deviation (from its 30-day rolling mean) with rainfall k days earlier
    res = {}
    for m, g in df.groupby("market"):
        g = g.set_index("date")
        dev = g["price"] - g["price"].rolling(30, min_periods=10).mean()
        res[m] = [dev.corr(g["rainfall_mm"].shift(k)) for k in range(0, 11)]
    lagcorr = pd.DataFrame(res, index=range(0, 11))
    lagcorr.mean(axis=1).plot(kind="bar", figsize=(7, 4), color="teal")
    plt.xlabel("Rainfall lag (days)"); plt.ylabel("Mean correlation across markets")
    plt.title("Price deviation vs lagged rainfall"); plt.tight_layout(); plt.savefig(OUT / "weather_lag_correlation.png", dpi=110); plt.close()

    c = wide.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(c.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(c))); ax.set_xticklabels(c.columns, rotation=60); ax.set_yticks(range(len(c))); ax.set_yticklabels(c.columns)
    fig.colorbar(im); ax.set_title("Price correlation between markets"); fig.tight_layout()
    fig.savefig(OUT / "market_price_correlation.png", dpi=110); plt.close(fig)

    summ.set_index("market")["pct_missing_target_days"].plot(kind="bar", figsize=(7, 4), color="darkorange")
    plt.ylabel("% of calendar days without observed target"); plt.title("Missing observed price days per market"); plt.tight_layout()
    plt.savefig(OUT / "missing_target_fraction.png", dpi=110); plt.close()
    print(summ[["market", "n_observed_price_days", "mean", "std", "cv_pct", "skewness", "pct_missing_target_days"]].round(2).to_string(index=False))
    print(f"  figures and tables written to {OUT}")


if __name__ == "__main__":
    main()
