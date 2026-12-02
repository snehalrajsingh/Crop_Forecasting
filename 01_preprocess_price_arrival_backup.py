"""STAGE 1 - Dataset 1: price & arrival (AGMARKNET-style).
raw/price_arrival_raw.csv -> interim/price_arrival_clean.csv + reports/price_quality_report.csv, price_cleaning_log.json

Steps: standardise names -> parse dates -> keep study window -> numeric coercion -> invalid values to NaN -> resolve duplicates
-> reindex every market to a complete daily calendar -> flag (never alter) outliers -> drop sparse markets. Missing targets remain missing; causal lag filling happens only in feature construction.
"""
import numpy as np
import pandas as pd
import config
from common import read_raw, norm_name, full_calendar, save_csv, write_json


def flag_outliers(price):
    """Robust flag: |price - rolling median| > k * 1.4826 * rolling MAD (window 15 days). Flags only; values are not changed."""
    med = price.rolling(15, center=True, min_periods=5).median()
    mad = (price - med).abs().rolling(15, center=True, min_periods=5).median()
    return ((price - med).abs() > config.OUTLIER_MAD_MULT * 1.4826 * mad.replace(0, np.nan)).fillna(False)


def main():
    config.ensure_dirs()
    df = read_raw(config.RAW_FILES["price"], config.PRICE_COLUMNS, required=["market", "date", "modal_price"])
    log = {"rows_raw": int(len(df))}

    df["market"] = norm_name(df["market"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    log["rows_invalid_date_dropped"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    in_window = df["date"].between(config.START_DATE, config.END_DATE)
    log["rows_outside_study_window_dropped"] = int((~in_window).sum())
    df = df[in_window].copy()

    for c in ("min_price", "max_price", "modal_price", "arrival"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("min_price", "max_price", "modal_price"):
        log[f"{c}_nonpositive_set_nan"] = int((df[c] <= 0).sum())
        df.loc[df[c] <= 0, c] = np.nan
    df.loc[df["arrival"] < 0, "arrival"] = np.nan
    both = df["min_price"].notna() & df["max_price"].notna() & df["modal_price"].notna()
    log["rows_modal_outside_min_max_flagged_only"] = int((both & ((df["modal_price"] < df["min_price"]) | (df["modal_price"] > df["max_price"]))).sum())

    dup = df.duplicated(["market", "date"], keep=False)
    log["rows_in_duplicate_market_date_groups"] = int(dup.sum())
    df = (df.groupby(["market", "date"], as_index=False)            # duplicates: mean price, summed arrival
            .agg(min_price=("min_price", "mean"), max_price=("max_price", "mean"),
                 modal_price=("modal_price", "mean"), arrival=("arrival", lambda s: s.sum(min_count=1))))

    days = full_calendar()
    parts, rep = [], []
    for market, g in df.groupby("market"):
        g = g.set_index("date").reindex(days)
        n_obs = int(g["modal_price"].notna().sum())
        row = {"market": market, "n_days": len(days), "n_observed": n_obs, "missing_frac_price": 1 - n_obs / len(days),
               "missing_frac_arrival": float(g["arrival"].isna().mean()),
               "first_observed": g["modal_price"].first_valid_index(), "last_observed": g["modal_price"].last_valid_index()}
        row["dropped"] = row["missing_frac_price"] > config.MAX_MISSING_FRAC
        row["n_outliers_flagged"] = int(flag_outliers(g["modal_price"]).sum())
        longest, cur = 0, 0
        for v in g["modal_price"].isna():
            cur = cur + 1 if v else 0
            longest = max(longest, cur)
        row["longest_gap_days"] = longest
        rep.append(row)
        out = pd.DataFrame(index=days)
        out["market"] = market
        out["price_imputed"] = g["modal_price"].isna()
        out["price_outlier_flag"] = flag_outliers(g["modal_price"])
        # Preserve observed values. In particular, NEVER impute the target price:
        # target labels must be real observations, not values reconstructed from future dates.
        out["price"] = g["modal_price"]
        out["min_price"] = g["min_price"]
        out["max_price"] = g["max_price"]
        out["arrival"] = g["arrival"]
        out.index.name = "date"
        parts.append(out.reset_index())
    report = pd.DataFrame(rep)
    log["markets_in_raw"], log["markets_dropped_too_sparse"] = len(report), int(report["dropped"].sum())
    if not parts:
        raise SystemExit("[ERROR] Every market was dropped for missing data; check the input or MAX_MISSING_FRAC.")
    clean = pd.concat(parts, ignore_index=True)[["market", "date", "price", "min_price", "max_price", "arrival", "price_imputed", "price_outlier_flag"]]
    log["markets_kept"] = int(clean["market"].nunique())
    log["rows_clean"] = int(len(clean))
    log["price_values_imputed"] = 0
    log["note"] = "Target prices are never imputed. Missing prices remain NaN; causal forward-filled lag features are created later and are never used as target labels."
    save_csv(clean, config.INTERIM_DIR / "price_arrival_clean.csv")
    save_csv(report, config.REPORTS_DIR / "price_quality_report.csv")
    write_json(log, config.REPORTS_DIR / "price_cleaning_log.json")


if __name__ == "__main__":
    main()
