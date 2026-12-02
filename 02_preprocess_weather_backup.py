"""STAGE 2 - Dataset 2: daily weather per station.
raw/weather_raw.csv -> interim/weather_clean.csv + reports/weather_quality_report.csv, weather_cleaning_log.json

Imputation choices (assumptions, documented): temperatures are smooth -> time interpolation (<= 7 days);
rainfall is NOT smooth -> a missing day is filled with that station's median rainfall for the same calendar month.
Every imputed value is flagged so its effect can be audited.
"""
import numpy as np
import pandas as pd
import config
from common import read_raw, norm_name, full_calendar, save_csv, write_json


def main():
    config.ensure_dirs()
    df = read_raw(config.RAW_FILES["weather"], config.WEATHER_COLUMNS, required=["station", "date", "rainfall_mm"])
    log = {"rows_raw": int(len(df))}
    df["station"] = norm_name(df["station"])
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    log["rows_invalid_date_dropped"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    inw = df["date"].between(config.START_DATE, config.END_DATE)
    log["rows_outside_study_window_dropped"] = int((~inw).sum())
    df = df[inw].copy()
    for c in ("rainfall_mm", "temp_max_c", "temp_min_c"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    bad_rain = (df["rainfall_mm"] < 0) | (df["rainfall_mm"] > config.RAIN_MAX_MM)
    log["rainfall_out_of_range_set_nan"] = int(bad_rain.sum())
    df.loc[bad_rain, "rainfall_mm"] = np.nan
    lo, hi = config.TEMP_RANGE_C
    for c in ("temp_max_c", "temp_min_c"):
        bad = (df[c] < lo) | (df[c] > hi)
        log[f"{c}_out_of_range_set_nan"] = int(bad.sum())
        df.loc[bad, c] = np.nan
    swapped = df["temp_max_c"] < df["temp_min_c"]
    log["rows_tmax_less_than_tmin_both_set_nan"] = int(swapped.sum())
    df.loc[swapped, ["temp_max_c", "temp_min_c"]] = np.nan
    log["rows_in_duplicate_station_date_groups"] = int(df.duplicated(["station", "date"], keep=False).sum())
    df = df.groupby(["station", "date"], as_index=False)[["rainfall_mm", "temp_max_c", "temp_min_c"]].mean()

    days = full_calendar()
    parts, rep = [], []
    for st, g in df.groupby("station"):
        g = g.set_index("date").reindex(days)
        rain_miss, temp_miss = g["rainfall_mm"].isna(), (g["temp_max_c"].isna() & g["temp_min_c"].isna())
        row = {"station": st, "n_days": len(days), "missing_frac_rain": float(rain_miss.mean()), "missing_frac_temp": float(temp_miss.mean())}
        row["dropped"] = max(row["missing_frac_rain"], row["missing_frac_temp"]) > config.MAX_MISSING_FRAC_WEATHER
        rep.append(row)
        out = pd.DataFrame(index=days)
        out["station"] = st
        out["rain_imputed"], out["temp_imputed"] = rain_miss, g["temp_max_c"].isna() | g["temp_min_c"].isna()
        # Causal-only imputation: use past observations, never centered interpolation,
        # backward fill, or full-period monthly medians that can import future information.
        # Leading gaps remain NaN and are excluded from feature rows until observations exist.
        out["rainfall_mm"] = g["rainfall_mm"].ffill(limit=7)
        for c in ("temp_max_c", "temp_min_c"):
            out[c] = g[c].ffill(limit=7)
        out["temp_mean_c"] = (out["temp_max_c"] + out["temp_min_c"]) / 2
        out.index.name = "date"
        parts.append(out.reset_index())
    report = pd.DataFrame(rep)
    if not parts:
        raise SystemExit("[ERROR] Every weather station was dropped for missing data.")
    clean = pd.concat(parts, ignore_index=True)[["station", "date", "rainfall_mm", "temp_max_c", "temp_min_c", "temp_mean_c", "rain_imputed", "temp_imputed"]]
    log.update({"stations_in_raw": len(report), "stations_dropped": int(report["dropped"].sum()), "rows_clean": int(len(clean)),
                "imputation_policy": "past-only forward fill up to 7 days; leading gaps and longer gaps remain missing"})
    save_csv(clean, config.INTERIM_DIR / "weather_clean.csv")
    save_csv(report, config.REPORTS_DIR / "weather_quality_report.csv")
    write_json(log, config.REPORTS_DIR / "weather_cleaning_log.json")


if __name__ == "__main__":
    main()
