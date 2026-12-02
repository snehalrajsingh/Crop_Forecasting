
"""
STAGE 4 - Merge Price, Geography and Weather Data

Inputs:
    interim/price_arrival_clean.csv
    interim/markets_clean.csv
    interim/weather_clean.csv

Outputs:
    processed/master_dataset.csv
    reports/merge_report.json
    reports/market_coverage_report.csv

Policy:
    - Price records form the master dataset spine.
    - All price markets are retained.
    - Missing geography never removes a market.
    - Missing weather never removes a market or price record.
    - Genuine target prices remain unchanged.
    - Weather coverage is reported separately.
    - Joins must not multiply or silently remove price records.
"""

import pandas as pd
import numpy as np

import config
from common import save_csv, write_json


def main():

    config.ensure_dirs()

    # --------------------------------------------------
    # 1. Load cleaned datasets
    # --------------------------------------------------

    price = pd.read_csv(
        config.INTERIM_DIR / "price_arrival_clean.csv",
        parse_dates=["date"]
    )

    mk = pd.read_csv(
        config.INTERIM_DIR / "markets_clean.csv"
    )

    wx = pd.read_csv(
        config.INTERIM_DIR / "weather_clean.csv",
        parse_dates=["date"]
    )

    if price.empty:
        raise SystemExit("[ERROR] Cleaned price dataset is empty.")

    required_price = {
        "market", "date", "price", "min_price",
        "max_price", "arrival", "price_missing_original",
        "price_outlier_flag"
    }

    required_geo = {
        "market", "district", "state", "latitude",
        "longitude", "weather_station"
    }

    required_weather = {
        "station", "date", "rainfall_mm",
        "temp_max_c", "temp_min_c", "temp_mean_c",
        "rain_missing_original", "rain_imputed",
        "temp_missing_original", "temp_imputed"
    }

    for name, frame, required in [
        ("price", price, required_price),
        ("geography", mk, required_geo),
        ("weather", wx, required_weather)
    ]:
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing columns: "
                f"{sorted(missing)}"
            )

    # --------------------------------------------------
    # 2. Validate input uniqueness
    # --------------------------------------------------

    if price.duplicated(["market", "date"]).any():
        raise ValueError(
            "Duplicate market-date records in cleaned price data."
        )

    if mk["market"].duplicated().any():
        raise ValueError(
            "Duplicate market records in geographic metadata."
        )

    if wx.duplicated(["station", "date"]).any():
        raise ValueError(
            "Duplicate station-date records in cleaned weather data."
        )

    price_markets = sorted(
        price["market"].dropna().unique().tolist()
    )

    original_rows = len(price)

    report = {
        "price_rows_before_merge": int(original_rows),
        "price_markets_before_merge": int(len(price_markets))
    }

    # --------------------------------------------------
    # 3. Left join geographic metadata
    # --------------------------------------------------

    m = price.merge(
        mk[
            [
                "market",
                "district",
                "state",
                "latitude",
                "longitude",
                "weather_station"
            ]
        ],
        on="market",
        how="left",
        validate="m:1",
        indicator="_geo_merge"
    )

    missing_geo_markets = sorted(
        m.loc[
            m["_geo_merge"] == "left_only",
            "market"
        ].unique().tolist()
    )

    m = m.drop(columns="_geo_merge")

    # Missing metadata stays missing.
    # No market is removed.

    # --------------------------------------------------
    # 4. Left join daily weather
    # --------------------------------------------------

    weather = wx.rename(
        columns={"station": "weather_station"}
    )

    m = m.merge(
        weather,
        on=["weather_station", "date"],
        how="left",
        validate="m:1",
        indicator="_weather_merge"
    )

    m["weather_record_matched"] = (
        m["_weather_merge"] == "both"
    )

    m = m.drop(columns="_weather_merge")

    # --------------------------------------------------
    # 5. Preserve correct missingness flags
    # --------------------------------------------------

    # A missing weather match means the original weather
    # observation was unavailable.
    for col in [
        "rain_missing_original",
        "temp_missing_original"
    ]:
        m[col] = m[col].fillna(True).astype(bool)

    for col in [
        "rain_imputed",
        "temp_imputed"
    ]:
        m[col] = m[col].fillna(False).astype(bool)

    # Missing price flag must agree with actual target.
    if not (
        m["price_missing_original"].astype(bool)
        == m["price"].isna()
    ).all():
        raise ValueError(
            "Price missingness flag does not match target values."
        )

    # --------------------------------------------------
    # 6. Rename daily mean temperature
    # --------------------------------------------------

    m = m.rename(
        columns={"temp_mean_c": "temp_c"}
    )

    # --------------------------------------------------
    # 7. Build market-level coverage report
    # --------------------------------------------------

    coverage_rows = []

    for market in price_markets:

        g = m[m["market"] == market]

        n = len(g)

        rain_valid = g["rainfall_mm"].notna()
        temp_valid = (
            g["temp_max_c"].notna()
            & g["temp_min_c"].notna()
        )

        price_valid = g["price"].notna()

        geo_valid = (
            g["latitude"].notna()
            & g["longitude"].notna()
        )

        coverage_rows.append({
            "market": market,
            "total_rows": int(n),
            "valid_price_targets": int(price_valid.sum()),
            "missing_price_targets": int((~price_valid).sum()),
            "price_coverage_pct": (
                float(100 * price_valid.mean()) if n else 0.0
            ),
            "valid_rainfall_rows": int(rain_valid.sum()),
            "rainfall_coverage_pct": (
                float(100 * rain_valid.mean()) if n else 0.0
            ),
            "valid_temperature_rows": int(temp_valid.sum()),
            "temperature_coverage_pct": (
                float(100 * temp_valid.mean()) if n else 0.0
            ),
            "valid_geography": bool(geo_valid.any()),
            "weather_station": (
                g["weather_station"].dropna().iloc[0]
                if g["weather_station"].notna().any()
                else None
            ),
            "rows_with_matched_weather": int(
                g["weather_record_matched"].sum()
            ),
            "market_retained": True
        })

    coverage = pd.DataFrame(coverage_rows)

    # --------------------------------------------------
    # 8. Prepare final master dataset
    # --------------------------------------------------

    cols = [
        "market",
        "date",
        "price",
        "min_price",
        "max_price",
        "arrival",
        "rainfall_mm",
        "temp_max_c",
        "temp_min_c",
        "temp_c",
        "price_missing_original",
        "price_outlier_flag",
        "rain_missing_original",
        "rain_imputed",
        "temp_missing_original",
        "temp_imputed",
        "weather_record_matched",
        "district",
        "state",
        "latitude",
        "longitude",
        "weather_station"
    ]

    m = m[cols].sort_values(
        ["market", "date"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 9. Final integrity checks
    # --------------------------------------------------

    if len(m) != original_rows:
        raise RuntimeError(
            f"Price row count changed during merge: "
            f"{original_rows} -> {len(m)}"
        )

    if sorted(m["market"].unique().tolist()) != price_markets:
        raise RuntimeError(
            "Market coverage changed during master merge."
        )

    if m.duplicated(["market", "date"]).any():
        raise RuntimeError(
            "Duplicate market-date rows created during merge."
        )

    if not np.array_equal(
        m["price"].isna().to_numpy(),
        m["price_missing_original"].astype(bool).to_numpy()
    ):
        raise RuntimeError(
            "Target missingness integrity check failed."
        )

    # --------------------------------------------------
    # 10. Generate merge report
    # --------------------------------------------------

    report.update({
        "master_rows": int(len(m)),
        "master_markets": int(m["market"].nunique()),
        "date_min": str(m["date"].min().date()),
        "date_max": str(m["date"].max().date()),
        "rows_lost_vs_price": 0,
        "markets_without_geographic_metadata": missing_geo_markets,
        "markets_dropped_for_missing_weather_or_geo": [],
        "markets_retained_despite_missing_weather_or_geo": (
            sorted(
                set(missing_geo_markets)
                | set(
                    coverage.loc[
                        coverage["rainfall_coverage_pct"].eq(0)
                        & coverage["temperature_coverage_pct"].eq(0),
                        "market"
                    ]
                )
            )
        ),
        "price_targets_imputed": 0,
        "market_retention_policy": (
            "All markets from the cleaned price dataset are retained. "
            "Missing geography or weather does not delete price records."
        )
    })

    # --------------------------------------------------
    # 11. Save outputs
    # --------------------------------------------------

    save_csv(
        m,
        config.PROCESSED_DIR / "master_dataset.csv"
    )

    save_csv(
        coverage,
        config.REPORTS_DIR / "market_coverage_report.csv"
    )

    write_json(
        report,
        config.REPORTS_DIR / "merge_report.json"
    )

    print("\nSTAGE 4 COMPLETED")
    print("------------------------------")
    print(f"Master rows: {len(m)}")
    print(f"Markets retained: {m['market'].nunique()}")
    print(f"Rows lost during merge: {original_rows - len(m)}")
    print(f"Markets without geography: {len(missing_geo_markets)}")
    print("Markets dropped: 0")

    print("\nMARKET COVERAGE")
    print(
        coverage[
            [
                "market",
                "valid_price_targets",
                "price_coverage_pct",
                "rainfall_coverage_pct",
                "temperature_coverage_pct"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
