
"""
STAGE 1 - Price and Arrival Preprocessing

Input:
    data/raw/price_arrival_raw.csv

Outputs:
    data/interim/price_arrival_clean.csv
    data/reports/price_quality_report.csv
    data/reports/price_cleaning_log.json

Policy:
    - Retain every market present in the raw price dataset.
    - Never impute target prices.
    - Invalid prices are converted to NaN.
    - Duplicate market-date records are aggregated.
    - Every market is reindexed to the complete study calendar.
    - Sparse markets are reported, never deleted.
    - Outlier detection is retrospective and reporting-only.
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


def flag_outliers(price):
    """
    Retrospective robust outlier flag.

    Uses a centered rolling median and MAD.
    Flags only; does not modify or remove observations.

    This flag must not be used as a forecasting predictor
    or as a causal real-time outlier detector.
    """

    med = price.rolling(
        window=15,
        center=True,
        min_periods=5
    ).median()

    mad = (
        (price - med)
        .abs()
        .rolling(
            window=15,
            center=True,
            min_periods=5
        )
        .median()
    )

    threshold = (
        config.OUTLIER_MAD_MULT
        * 1.4826
        * mad.replace(0, np.nan)
    )

    return (
        (price - med).abs() > threshold
    ).fillna(False)


def main():

    config.ensure_dirs()

    # --------------------------------------------------
    # 1. Load raw data
    # --------------------------------------------------

    df = read_raw(
        config.RAW_FILES["price"],
        config.PRICE_COLUMNS,
        required=["market", "date", "modal_price"]
    )

    log = {
        "rows_raw": int(len(df))
    }

    # --------------------------------------------------
    # 2. Standardise market names and dates
    # --------------------------------------------------

    df["market"] = norm_name(df["market"])

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    invalid_market = df["market"].isna()
    invalid_date = df["date"].isna()

    log["rows_invalid_market_dropped"] = int(
        invalid_market.sum()
    )

    log["rows_invalid_date_dropped"] = int(
        invalid_date.sum()
    )

    df = df[
        ~invalid_market & ~invalid_date
    ].copy()

    # --------------------------------------------------
    # 3. Restrict to study period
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
            "[ERROR] No valid price records found "
            "inside the configured study period."
        )

    # --------------------------------------------------
    # 4. Numeric conversion
    # --------------------------------------------------

    numeric_columns = [
        "min_price",
        "max_price",
        "modal_price",
        "arrival"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # --------------------------------------------------
    # 5. Validate price observations
    # --------------------------------------------------

    for col in (
        "min_price",
        "max_price",
        "modal_price"
    ):

        invalid = df[col].notna() & (df[col] <= 0)

        log[f"{col}_nonpositive_set_nan"] = int(
            invalid.sum()
        )

        df.loc[invalid, col] = np.nan

    invalid_arrival = (
        df["arrival"].notna()
        & (df["arrival"] < 0)
    )

    log["negative_arrivals_set_nan"] = int(
        invalid_arrival.sum()
    )

    df.loc[invalid_arrival, "arrival"] = np.nan

    # Flag modal prices outside reported min/max.
    both = (
        df["min_price"].notna()
        & df["max_price"].notna()
        & df["modal_price"].notna()
    )

    outside_range = both & (
        (df["modal_price"] < df["min_price"])
        | (df["modal_price"] > df["max_price"])
    )

    log["rows_modal_outside_min_max_flagged_only"] = int(
        outside_range.sum()
    )

    # --------------------------------------------------
    # 6. Resolve duplicate market-date records
    # --------------------------------------------------

    duplicate_mask = df.duplicated(
        ["market", "date"],
        keep=False
    )

    log["rows_in_duplicate_market_date_groups"] = int(
        duplicate_mask.sum()
    )

    df = (
        df.groupby(
            ["market", "date"],
            as_index=False
        )
        .agg(
            min_price=("min_price", "mean"),
            max_price=("max_price", "mean"),
            modal_price=("modal_price", "mean"),
            arrival=(
                "arrival",
                lambda s: s.sum(min_count=1)
            )
        )
    )

    # --------------------------------------------------
    # 7. Reindex every market to full daily calendar
    # --------------------------------------------------

    days = full_calendar()

    parts = []
    reports = []

    for market, group in df.groupby("market"):

        group = (
            group.set_index("date")
            .reindex(days)
        )

        observed_price = group["modal_price"].notna()

        missing_price = ~observed_price

        n_observed = int(observed_price.sum())
        n_days = int(len(days))

        missing_fraction = (
            1 - n_observed / n_days
            if n_days else 1.0
        )

        # ----------------------------------------------
        # 8. Market-level quality report
        # ----------------------------------------------

        longest_gap = 0
        current_gap = 0

        for missing in missing_price:

            if missing:
                current_gap += 1
            else:
                current_gap = 0

            longest_gap = max(
                longest_gap,
                current_gap
            )

        outlier_flags = flag_outliers(
            group["modal_price"]
        )

        reports.append({
            "market": market,
            "n_days": n_days,
            "n_observed": n_observed,
            "n_missing": int(missing_price.sum()),
            "missing_frac_price": float(missing_fraction),
            "exceeds_missing_threshold": bool(
                missing_fraction > config.MAX_MISSING_FRAC
            ),
            "first_observed": group[
                "modal_price"
            ].first_valid_index(),
            "last_observed": group[
                "modal_price"
            ].last_valid_index(),
            "longest_gap_days": int(longest_gap),
            "n_outliers_flagged": int(
                outlier_flags.sum()
            ),
            "retained_in_dataset": True
        })

        # ----------------------------------------------
        # 9. Build cleaned daily market dataset
        # ----------------------------------------------

        out = pd.DataFrame(index=days)

        out["market"] = market

        # Original target missingness.
        out["price_missing_original"] = missing_price

        # Outlier flags only; prices remain unchanged.
        out["price_outlier_flag"] = outlier_flags

        # Genuine observations only.
        # Missing target prices remain NaN.
        out["price"] = group["modal_price"]

        out["min_price"] = group["min_price"]
        out["max_price"] = group["max_price"]
        out["arrival"] = group["arrival"]

        out.index.name = "date"

        parts.append(
            out.reset_index()
        )

    # --------------------------------------------------
    # 10. Combine all markets
    # --------------------------------------------------

    if not parts:
        raise SystemExit(
            "[ERROR] No market records available after "
            "basic data validation."
        )

    clean = pd.concat(
        parts,
        ignore_index=True
    )

    clean = clean[
        [
            "market",
            "date",
            "price",
            "min_price",
            "max_price",
            "arrival",
            "price_missing_original",
            "price_outlier_flag"
        ]
    ]

    clean = clean.sort_values(
        ["market", "date"]
    ).reset_index(drop=True)

    report = pd.DataFrame(reports)

    # --------------------------------------------------
    # 11. Final integrity checks
    # --------------------------------------------------

    market_count = int(
        clean["market"].nunique()
    )

    if clean.duplicated(
        ["market", "date"]
    ).any():

        raise RuntimeError(
            "Duplicate market-date records remain."
        )

    # Missing targets must never be replaced.
    missing_target_count = int(
        clean["price"].isna().sum()
    )

    flagged_missing_count = int(
        clean["price_missing_original"].sum()
    )

    if missing_target_count != flagged_missing_count:

        raise RuntimeError(
            "Price missingness flag does not match "
            "the actual missing target values."
        )

    if clean["price"].notna().any():

        if not np.isfinite(
            clean.loc[
                clean["price"].notna(),
                "price"
            ]
        ).all():

            raise RuntimeError(
                "Non-finite target prices detected."
            )

    # --------------------------------------------------
    # 12. Cleaning log
    # --------------------------------------------------

    log.update({
        "markets_in_raw": market_count,
        "markets_retained": market_count,
        "markets_dropped": [],
        "rows_clean": int(len(clean)),
        "missing_target_rows": missing_target_count,
        "price_values_imputed": 0,
        "duplicate_market_date_records_remaining": 0,
        "date_min": str(clean["date"].min().date()),
        "date_max": str(clean["date"].max().date()),
        "imputation_policy": (
            "Target prices are never imputed. "
            "Missing target prices remain NaN. "
            "Causal forward-filled lag features are handled "
            "later during feature engineering."
        ),
        "market_retention_policy": (
            "All markets with valid market identifiers "
            "and in-window raw records are retained, "
            "regardless of missing-price percentage."
        )
    })

    # --------------------------------------------------
    # 13. Save outputs
    # --------------------------------------------------

    save_csv(
        clean,
        config.INTERIM_DIR / "price_arrival_clean.csv"
    )

    save_csv(
        report,
        config.REPORTS_DIR / "price_quality_report.csv"
    )

    write_json(
        log,
        config.REPORTS_DIR / "price_cleaning_log.json"
    )

    print("\nSTAGE 1 COMPLETED")
    print("------------------------------")
    print(f"Markets retained: {market_count}")
    print(f"Daily rows: {len(clean)}")
    print(f"Missing target prices: {missing_target_count}")
    print("Target prices imputed: 0")
    print("Markets dropped: 0")

    print("\nMARKET COVERAGE")
    print(
        report[
            [
                "market",
                "n_observed",
                "n_missing",
                "missing_frac_price"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
