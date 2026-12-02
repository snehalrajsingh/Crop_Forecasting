
"""
STAGE 2 - Weather Preprocessing

Input:
    data/raw/weather_raw.csv

Outputs:
    data/interim/weather_clean.csv
    data/reports/weather_quality_report.csv
    data/reports/weather_cleaning_log.json

Policy:
    - Retain every valid weather station.
    - Invalid dates and out-of-range observations are handled explicitly.
    - Duplicate station-date records are aggregated.
    - Rainfall is never automatically imputed.
    - Temperature is forward-filled using past observations only,
      with a maximum gap of 7 days.
    - Leading gaps and longer gaps remain NaN.
    - Original missingness and successful imputation are recorded separately.
    - Poor weather coverage never deletes a station or market.
"""

import numpy as np
import pandas as pd

import config
from common import (
    read_raw,
    norm_name,
    full_calendar,
    save_csv,
    write_json,
)


def main():

    config.ensure_dirs()

    # --------------------------------------------------
    # 1. Load weather data
    # --------------------------------------------------

    df = read_raw(
        config.RAW_FILES["weather"],
        config.WEATHER_COLUMNS,
        required=["station", "date", "rainfall_mm"]
    )

    log = {
        "rows_raw": int(len(df))
    }

    df["station"] = norm_name(df["station"])

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    invalid_station = df["station"].isna()
    invalid_date = df["date"].isna()

    log["rows_invalid_station_dropped"] = int(
        invalid_station.sum()
    )

    log["rows_invalid_date_dropped"] = int(
        invalid_date.sum()
    )

    df = df[
        ~invalid_station & ~invalid_date
    ].copy()

    # --------------------------------------------------
    # 2. Study-period filtering
    # --------------------------------------------------

    in_window = df["date"].between(
        config.START_DATE,
        config.END_DATE
    )

    log["rows_outside_study_window_dropped"] = int(
        (~in_window).sum()
    )

    df = df[in_window].copy()

    if df.empty:
        raise SystemExit(
            "[ERROR] No valid weather records found "
            "inside the configured study period."
        )

    # --------------------------------------------------
    # 3. Numeric conversion
    # --------------------------------------------------

    for col in (
        "rainfall_mm",
        "temp_max_c",
        "temp_min_c"
    ):
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # --------------------------------------------------
    # 4. Validate rainfall
    # --------------------------------------------------

    bad_rain = (
        df["rainfall_mm"].notna()
        & (
            (df["rainfall_mm"] < 0)
            | (df["rainfall_mm"] > config.RAIN_MAX_MM)
        )
    )

    log["rainfall_out_of_range_set_nan"] = int(
        bad_rain.sum()
    )

    df.loc[bad_rain, "rainfall_mm"] = np.nan

    # --------------------------------------------------
    # 5. Validate temperatures
    # --------------------------------------------------

    lo, hi = config.TEMP_RANGE_C

    for col in ("temp_max_c", "temp_min_c"):

        bad = (
            df[col].notna()
            & (
                (df[col] < lo)
                | (df[col] > hi)
            )
        )

        log[f"{col}_out_of_range_set_nan"] = int(
            bad.sum()
        )

        df.loc[bad, col] = np.nan

    # If maximum temperature is lower than minimum,
    # both observations are considered invalid.
    swapped = (
        df["temp_max_c"].notna()
        & df["temp_min_c"].notna()
        & (df["temp_max_c"] < df["temp_min_c"])
    )

    log["rows_tmax_less_than_tmin_both_set_nan"] = int(
        swapped.sum()
    )

    df.loc[
        swapped,
        ["temp_max_c", "temp_min_c"]
    ] = np.nan

    # --------------------------------------------------
    # 6. Aggregate duplicate station-date records
    # --------------------------------------------------

    duplicate_mask = df.duplicated(
        ["station", "date"],
        keep=False
    )

    log["rows_in_duplicate_station_date_groups"] = int(
        duplicate_mask.sum()
    )

    df = (
        df.groupby(
            ["station", "date"],
            as_index=False
        )[
            [
                "rainfall_mm",
                "temp_max_c",
                "temp_min_c"
            ]
        ]
        .mean()
    )

    # --------------------------------------------------
    # 7. Reindex each station to full calendar
    # --------------------------------------------------

    days = full_calendar()

    parts = []
    reports = []

    max_fill_gap = 7

    for station, group in df.groupby("station"):

        group = (
            group.set_index("date")
            .reindex(days)
        )

        # Original missingness, before imputation.
        rain_missing_original = (
            group["rainfall_mm"].isna()
        )

        temp_missing_original = (
            group["temp_max_c"].isna()
            | group["temp_min_c"].isna()
        )

        # ----------------------------------------------
        # 8. Causal temperature imputation
        # ----------------------------------------------

        temp_max = group["temp_max_c"].ffill(
            limit=max_fill_gap
        )

        temp_min = group["temp_min_c"].ffill(
            limit=max_fill_gap
        )

        # A temperature is considered imputed only when
        # an original missing value has been filled.
        temp_max_imputed = (
            group["temp_max_c"].isna()
            & temp_max.notna()
        )

        temp_min_imputed = (
            group["temp_min_c"].isna()
            & temp_min.notna()
        )

        temp_imputed = (
            temp_max_imputed
            | temp_min_imputed
        )

        # Rainfall remains unchanged.
        # No synthetic rainfall values are generated.
        rainfall = group["rainfall_mm"].copy()

        # ----------------------------------------------
        # 9. Station coverage report
        # ----------------------------------------------

        rain_missing_frac = float(
            rain_missing_original.mean()
        )

        temp_missing_frac = float(
            temp_missing_original.mean()
        )

        reports.append({
            "station": station,
            "n_days": int(len(days)),
            "missing_frac_rain_original": rain_missing_frac,
            "missing_frac_temp_original": temp_missing_frac,
            "rain_missing_original_count": int(
                rain_missing_original.sum()
            ),
            "temp_missing_original_count": int(
                temp_missing_original.sum()
            ),
            "rain_values_imputed": 0,
            "temp_values_imputed": int(
                temp_imputed.sum()
            ),
            "rain_values_remaining_missing": int(
                rainfall.isna().sum()
            ),
            "temp_max_remaining_missing": int(
                temp_max.isna().sum()
            ),
            "temp_min_remaining_missing": int(
                temp_min.isna().sum()
            ),
            "exceeds_missing_threshold": bool(
                max(
                    rain_missing_frac,
                    temp_missing_frac
                ) > config.MAX_MISSING_FRAC_WEATHER
            ),
            "retained_in_dataset": True
        })

        # ----------------------------------------------
        # 10. Build station output
        # ----------------------------------------------

        out = pd.DataFrame(index=days)

        out["station"] = station

        out["rainfall_mm"] = rainfall
        out["temp_max_c"] = temp_max
        out["temp_min_c"] = temp_min

        out["temp_mean_c"] = (
            temp_max + temp_min
        ) / 2

        out["rain_missing_original"] = (
            rain_missing_original
        )

        out["rain_imputed"] = False

        out["temp_missing_original"] = (
            temp_missing_original
        )

        out["temp_imputed"] = temp_imputed

        out.index.name = "date"

        parts.append(
            out.reset_index()
        )

    # --------------------------------------------------
    # 11. Combine station outputs
    # --------------------------------------------------

    if not parts:
        raise SystemExit(
            "[ERROR] No weather stations available."
        )

    clean = pd.concat(
        parts,
        ignore_index=True
    )

    clean = clean[
        [
            "station",
            "date",
            "rainfall_mm",
            "temp_max_c",
            "temp_min_c",
            "temp_mean_c",
            "rain_missing_original",
            "rain_imputed",
            "temp_missing_original",
            "temp_imputed"
        ]
    ]

    clean = clean.sort_values(
        ["station", "date"]
    ).reset_index(drop=True)

    report = pd.DataFrame(reports)

    # --------------------------------------------------
    # 12. Integrity checks
    # --------------------------------------------------

    if clean.duplicated(
        ["station", "date"]
    ).any():

        raise RuntimeError(
            "Duplicate station-date records remain."
        )

    if clean["rain_imputed"].any():
        raise RuntimeError(
            "Rainfall was unexpectedly imputed."
        )

    if (
        clean["temp_imputed"]
        & clean["temp_mean_c"].isna()
    ).any():

        raise RuntimeError(
            "Temperature imputation flag is inconsistent "
            "with the resulting mean temperature."
        )

    # --------------------------------------------------
    # 13. Cleaning log
    # --------------------------------------------------

    log.update({
        "stations_in_raw": int(report["station"].nunique()),
        "stations_retained": int(clean["station"].nunique()),
        "stations_dropped": [],
        "rows_clean": int(len(clean)),
        "rainfall_values_imputed": 0,
        "temperature_values_imputed": int(
            clean["temp_imputed"].sum()
        ),
        "duplicate_station_date_records_remaining": 0,
        "imputation_policy": (
            "Rainfall is not imputed. Temperature maximum "
            "and minimum use causal forward-fill up to "
            "7 days. Leading gaps and longer gaps remain NaN."
        ),
        "station_retention_policy": (
            "All stations with valid station identifiers "
            "and in-window records are retained regardless "
            "of missing-data percentage."
        )
    })

    # --------------------------------------------------
    # 14. Save outputs
    # --------------------------------------------------

    save_csv(
        clean,
        config.INTERIM_DIR / "weather_clean.csv"
    )

    save_csv(
        report,
        config.REPORTS_DIR / "weather_quality_report.csv"
    )

    write_json(
        log,
        config.REPORTS_DIR / "weather_cleaning_log.json"
    )

    print("\nSTAGE 2 COMPLETED")
    print("------------------------------")
    print(f"Stations retained: {clean['station'].nunique()}")
    print(f"Daily rows: {len(clean)}")
    print(f"Rainfall values imputed: 0")
    print(
        "Temperature values imputed:",
        int(clean["temp_imputed"].sum())
    )
    print("Stations dropped: 0")


if __name__ == "__main__":
    main()
