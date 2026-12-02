"""STAGE 5 - Quality gate on the master dataset (runs BEFORE any EDA / modelling).
Exits with a non-zero status if a hard check fails, so run_all.py stops instead of training on bad data.
Writes reports/master_validation.json.
"""
import sys
import pandas as pd
import config
from common import full_calendar, write_json


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "master_dataset.csv", parse_dates=["date"])
    nb = pd.read_csv(config.INTERIM_DIR / "market_neighbours.csv")
    days, n_mk = full_calendar(), df["market"].nunique()
    lo, hi = config.TEMP_RANGE_C
    hard = {
        "required_columns_present": all(c in df.columns for c in ["market", "date", "price", "arrival", "rainfall_mm", "temp_c"]),
        "no_duplicate_market_date": not df.duplicated(["market", "date"]).any(),
        "complete_daily_calendar_for_every_market": bool(len(df) == len(days) * n_mk and df.groupby("market")["date"].nunique().eq(len(days)).all()),
        "date_range_matches_study_window": bool(df["date"].min() == days[0] and df["date"].max() == days[-1]),
        "at_least_one_observed_price_per_market": bool(df.groupby("market")["price"].apply(lambda s: s.notna().any()).all()),
        "at_least_one_observed_weather_value_per_market": bool(df.groupby("market")[["rainfall_mm", "temp_c"]].apply(lambda x: x.notna().any().any()).all()),
        "observed_prices_positive": bool((df.loc[df["price"].notna(), "price"] > 0).all()),
        "observed_rainfall_non_negative": bool((df.loc[df["rainfall_mm"].notna(), "rainfall_mm"] >= 0).all()),
        "observed_temperature_in_plausible_range": bool(df.loc[df["temp_c"].notna(), "temp_c"].between(lo, hi).all()),
        "at_least_3_markets": bool(n_mk >= 3),
    }
    imputed = df.groupby("market")["price_imputed"].mean()
    missing_price = df.groupby("market")["price"].apply(lambda s: float(s.isna().mean()))
    missing_weather = df.groupby("market")[["rainfall_mm", "temp_c"]].apply(lambda x: float(x.isna().any(axis=1).mean()))
    n_nb = nb.groupby("market").size().reindex(df["market"].unique()).fillna(0)
    warnings = {
        "markets_with_over_10pct_missing_observed_prices": missing_price[missing_price > 0.10].round(3).to_dict(),
        "markets_with_over_10pct_missing_daily_weather": missing_weather[missing_weather > 0.10].round(3).to_dict(),
        "markets_with_fewer_neighbours_than_requested": n_nb[n_nb < config.N_NEIGHBOURS].astype(int).to_dict(),
        "outlier_flagged_rows": int(df["price_outlier_flag"].sum()),
    }
    result = {"passed": all(hard.values()), "hard_checks": hard, "warnings": warnings,
              "n_markets": int(n_mk), "n_rows": int(len(df))}
    write_json(result, config.REPORTS_DIR / "master_validation.json")
    for k, v in hard.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("  warnings:", warnings)
    if not result["passed"]:
        sys.exit("[ERROR] Master dataset failed validation; fix the preprocessing before modelling.")


if __name__ == "__main__":
    main()
