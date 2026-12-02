
"""
STAGE 5 - Quality gate on the master dataset.

Validates data integrity and market retention before EDA/modelling.
Missing target prices and missing weather are reported, not fabricated.
Markets with insufficient observations remain in the dataset.
Writes reports/master_validation.json.
"""

import sys
import pandas as pd
import config
from common import full_calendar, write_json


def main():
    master_path = config.PROCESSED_DIR / "master_dataset.csv"
    price_path = config.PROCESSED_DIR / "price_arrival_clean.csv"
    neighbours_path = config.INTERIM_DIR / "market_neighbours.csv"

    df = pd.read_csv(master_path, parse_dates=["date"])
    prices = pd.read_csv(price_path)
    nb = pd.read_csv(neighbours_path)

    days = full_calendar()

    # The raw price dataset defines the forecasting market universe.
    expected_markets = set(prices["market"].dropna().astype(str).str.strip())
    actual_markets = set(df["market"].dropna().astype(str).str.strip())

    missing_markets = sorted(expected_markets - actual_markets)
    unexpected_markets = sorted(actual_markets - expected_markets)

    n_markets = len(actual_markets)
    lo, hi = config.TEMP_RANGE_C

    required_columns = [
        "market", "date", "price", "arrival",
        "rainfall_mm", "temp_c",
        "price_missing_original", "price_outlier_flag",
        "rain_missing_original", "rain_imputed",
        "temp_missing_original", "temp_imputed",
        "weather_record_matched",
        "latitude", "longitude", "weather_station"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    # Use safe fallbacks so the report can still be generated
    # when a required column is missing.
    has_price = "price" in df.columns
    has_weather = all(
        col in df.columns for col in ["rainfall_mm", "temp_c"]
    )

    if has_price:
        price_missing = df.groupby("market")["price"].apply(
            lambda s: float(s.isna().mean())
        )
        observed_price_count = df.groupby("market")["price"].count()
    else:
        price_missing = pd.Series(dtype=float)
        observed_price_count = pd.Series(dtype=int)

    if has_weather:
        missing_weather = df.groupby("market")[
            ["rainfall_mm", "temp_c"]
        ].apply(lambda x: float(x.isna().any(axis=1).mean()))

        observed_weather_count = df.groupby("market")[
            ["rainfall_mm", "temp_c"]
        ].apply(lambda x: int(x.notna().any(axis=1).sum()))
    else:
        missing_weather = pd.Series(dtype=float)
        observed_weather_count = pd.Series(dtype=int)

    # Hard checks: structural integrity and target-data integrity.
    hard = {
        "required_columns_present": len(missing_columns) == 0,

        "all_expected_price_markets_retained":
            len(missing_markets) == 0,

        "no_unexpected_markets":
            len(unexpected_markets) == 0,

        "no_duplicate_market_date":
            not df.duplicated(["market", "date"]).any(),

        "complete_daily_calendar_for_every_market": bool(
            len(df) == len(days) * n_markets
            and df.groupby("market")["date"]
            .nunique().eq(len(days)).all()
        ),

        "date_range_matches_study_window": bool(
            not df.empty
            and df["date"].min() == days[0]
            and df["date"].max() == days[-1]
        ),

        "observed_prices_positive": bool(
            has_price
            and (
                df.loc[df["price"].notna(), "price"] > 0
            ).all()
        ),

        "observed_rainfall_non_negative": bool(
            "rainfall_mm" in df.columns
            and (
                df.loc[df["rainfall_mm"].notna(), "rainfall_mm"] >= 0
            ).all()
        ),

        "observed_temperature_in_plausible_range": bool(
            "temp_c" in df.columns
            and df.loc[df["temp_c"].notna(), "temp_c"]
            .between(lo, hi).all()
        ),

        "price_missing_flag_matches_target_missingness": bool(
            "price_missing_original" in df.columns
            and df["price_missing_original"].notna().all()
            and (
                df["price_missing_original"].astype(bool)
                == df["price"].isna()
            ).all()
        ),

        "no_imputed_target_prices": bool(
            has_price
            and df.loc[
                df["price_missing_original"].astype(bool), "price"
            ].isna().all()
        ) if "price_missing_original" in df.columns else False,

        "at_least_3_expected_markets":
            len(expected_markets) >= 3,
    }

    # Neighbour coverage is informational. A market with missing
    # coordinates must not disappear because it has no neighbours.
    if "market" in nb.columns:
        n_nb = (
            nb.groupby("market").size()
            .reindex(sorted(expected_markets))
            .fillna(0)
        )
    else:
        n_nb = pd.Series(0, index=sorted(expected_markets))

    warnings = {
        "markets_with_no_observed_price": sorted(
            observed_price_count[
                observed_price_count == 0
            ].index.astype(str).tolist()
        ),

        "markets_with_over_10pct_missing_prices":
            price_missing[price_missing > 0.10].round(3).to_dict(),

        "markets_with_over_10pct_missing_weather":
            missing_weather[
                missing_weather > 0.10
            ].round(3).to_dict(),

        "markets_with_no_observed_weather": sorted(
            observed_weather_count[
                observed_weather_count == 0
            ].index.astype(str).tolist()
        ),

        "markets_with_fewer_neighbours_than_requested":
            n_nb[n_nb < config.N_NEIGHBOURS].astype(int).to_dict(),

        "markets_missing_from_master": missing_markets,

        "unexpected_markets_in_master": unexpected_markets,

        "outlier_flagged_rows": (
            int(df["price_outlier_flag"].fillna(False).astype(bool).sum())
            if "price_outlier_flag" in df.columns else None
        ),

        "missing_required_columns": missing_columns,
    }

    result = {
        "passed": all(hard.values()),
        "hard_checks": hard,
        "warnings": warnings,
        "n_expected_markets": int(len(expected_markets)),
        "n_markets_in_master": int(n_markets),
        "n_rows": int(len(df)),
        "expected_market_list": sorted(expected_markets),
        "actual_market_list": sorted(actual_markets),
        "market_price_coverage": {
            str(m): {
                "observed_price_days": int(
                    observed_price_count.get(m, 0)
                ),
                "missing_price_fraction": round(
                    float(price_missing.get(m, 1.0)), 4
                ),
                "training_observation_available":
                    bool(observed_price_count.get(m, 0) > 0),
            }
            for m in sorted(expected_markets)
        },
    }

    write_json(
        result,
        config.REPORTS_DIR / "master_validation.json"
    )

    print("\nSTAGE 5 - MASTER DATA VALIDATION")

    for name, passed in hard.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")

    print("\nMarket coverage:")
    print(f"  Expected markets: {len(expected_markets)}")
    print(f"  Master markets:   {n_markets}")
    print(f"  Master rows:      {len(df)}")

    print("\nWarnings:")
    for name, value in warnings.items():
        if value:
            print(f"  {name}: {value}")

    if not result["passed"]:
        sys.exit(
            "[ERROR] Master dataset failed validation. "
            "Review reports/master_validation.json."
        )

    print("\n[PASS] Master dataset passed the structural quality gate.")


if __name__ == "__main__":
    main()
