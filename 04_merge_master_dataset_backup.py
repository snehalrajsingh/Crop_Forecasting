"""STAGE 4 - Merge the three cleaned datasets into ONE master daily dataset.
interim/price_arrival_clean.csv  (market, date)
  + interim/markets_clean.csv   (market -> district, lat, lon, weather_station)
  + interim/weather_clean.csv   (weather_station, date)
-> processed/master_dataset.csv + reports/merge_report.json

Join rules: price rows are the spine (left join). A market with no matching weather is dropped (config.REQUIRE_WEATHER) and reported.
Neighbour/distance tables are relational, not daily, so they are joined later (feature engineering) rather than here.
"""
import pandas as pd
import config
from common import save_csv, write_json


def main():
    config.ensure_dirs()
    price = pd.read_csv(config.INTERIM_DIR / "price_arrival_clean.csv", parse_dates=["date"])
    mk = pd.read_csv(config.INTERIM_DIR / "markets_clean.csv")
    wx = pd.read_csv(config.INTERIM_DIR / "weather_clean.csv", parse_dates=["date"])
    rep = {"price_rows": int(len(price)), "price_markets": int(price["market"].nunique())}

    m = price.merge(mk[["market", "district", "state", "latitude", "longitude", "weather_station"]], on="market", how="left", validate="m:1")
    no_geo = sorted(m.loc[m["weather_station"].isna(), "market"].unique())
    rep["markets_without_geo_row"] = no_geo
    m = m.merge(wx.rename(columns={"station": "weather_station"}), on=["weather_station", "date"], how="left", validate="m:1")
    # A few missing daily weather values are not grounds to discard an entire market.
    # Drop only markets with no matched weather observations at all; remaining gaps
    # stay NaN and are excluded from model rows unless a past-only fill is available.
    wx_cols = [c for c in ("rainfall_mm", "temp_max_c", "temp_min_c") if c in m.columns]
    has_any_weather = m.groupby("market")[wx_cols].apply(lambda x: x.notna().any().any())
    no_wx = sorted(has_any_weather[~has_any_weather].index.tolist())
    rep["markets_without_any_weather_observations"] = no_wx
    if config.REQUIRE_WEATHER:
        drop = set(no_geo) | set(no_wx)
        m = m[~m["market"].isin(drop)]
        rep["markets_dropped_for_missing_weather_or_geo"] = sorted(drop)
    m = m.rename(columns={"temp_mean_c": "temp_c"})                  # 'temp_c' (daily mean) is what features.py / serve_forecast.py read
    cols = ["market", "date", "price", "min_price", "max_price", "arrival", "rainfall_mm", "temp_max_c", "temp_min_c", "temp_c",
            "price_imputed", "price_outlier_flag", "rain_imputed", "temp_imputed", "district", "state", "latitude", "longitude", "weather_station"]
    m = m[cols].sort_values(["market", "date"]).reset_index(drop=True)
    rep.update({"master_rows": int(len(m)), "master_markets": int(m["market"].nunique()),
                "date_min": str(m["date"].min().date()), "date_max": str(m["date"].max().date()),
                "rows_lost_vs_price": int(len(price) - len(m))})
    save_csv(m, config.PROCESSED_DIR / "master_dataset.csv")
    write_json(rep, config.REPORTS_DIR / "merge_report.json")


if __name__ == "__main__":
    main()
