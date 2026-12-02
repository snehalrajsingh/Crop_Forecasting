"""STAGE 7 - Feature engineering on the master dataset.
processed/master_dataset.csv + interim/market_neighbours.csv -> processed/features_all.csv,
reports/feature_dictionary.csv, reports/feature_correlation.csv

Row t = everything known at the END of day t; target = price on day t+1 (see features.py for the leakage rules).
features_all.csv holds EVERY feature column; the feature sets A-E (features.FEATURE_SETS) are column subsets chosen at training time."""
import numpy as np
import pandas as pd
import config
from common import save_csv, load_neighbours
from features import make_xy, to_wide, FEATURE_SETS


def describe(col):
    if col.startswith("price_lag"):
        return "price", f"Own modal price {col[-1]} day(s) before day t (lag {col[-1]})"
    if col.startswith(("month_", "dow_", "doy_")):
        return "calendar", f"Cyclic (sin/cos) encoding of month / day-of-week / day-of-year of the TARGET day"
    if col.startswith("rain_lag"):
        return "weather", f"Rainfall (mm) {col[-1]} day(s) before day t (lag 0 = day t itself)"
    if col.startswith("temp_lag"):
        return "weather", f"Mean temperature (C) {col[-1]} day(s) before day t (lag 0 = day t itself)"
    if col.startswith("nb"):
        return "neighbours", f"Price of the rank-{col[2]} nearest market, lag {col[-1]} day(s)"
    return "other", ""


def main():
    config.ensure_dirs()
    panel = pd.read_csv(config.PROCESSED_DIR / "master_dataset.csv", parse_dates=["date"])
    neighbours, _ = load_neighbours()
    price_w, rain_w, temp_w = (to_wide(panel, c) for c in ("price", "rainfall_mm", "temp_c"))
    frames = []
    for m in price_w.columns:
        X, y, td = make_xy(m, FEATURE_SETS["E_full"], price_w, rain_w, temp_w, neighbours)
        f = X.reset_index().rename(columns={"index": "date", "date": "date"})
        f.insert(0, "market", m)
        f.insert(2, "target_date", td.values)
        f.insert(3, "target", y.values)
        frames.append(f)
    feats = pd.concat(frames, ignore_index=True)
    save_csv(feats, config.PROCESSED_DIR / "features_all.csv")

    cols = [c for c in feats.columns if c not in ("market", "date", "target_date", "target")]
    save_csv(pd.DataFrame([{"feature": c, "group": describe(c)[0], "description": describe(c)[1]} for c in cols]),
             config.REPORTS_DIR / "feature_dictionary.csv")

    lab = feats[feats["target"].notna()].copy()
    lab["target_change"] = lab["target"] - lab["price_lag0"]
    corr = {}
    for m, g in lab.groupby("market"):
        corr[m] = g[cols].apply(lambda s: s.corr(g["target_change"]) if s.notna().sum() > 10 else np.nan)
    corr = pd.DataFrame(corr)
    out = pd.DataFrame({"mean_corr_with_next_day_change": corr.mean(axis=1), "mean_abs_corr": corr.abs().mean(axis=1)}).sort_values("mean_abs_corr", ascending=False)
    out.insert(0, "group", [describe(c)[0] for c in out.index])
    save_csv(out.reset_index().rename(columns={"index": "feature"}), config.REPORTS_DIR / "feature_correlation.csv")
    print(out.head(8).round(3).to_string())


if __name__ == "__main__":
    main()
