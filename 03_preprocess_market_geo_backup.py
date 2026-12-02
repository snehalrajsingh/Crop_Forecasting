"""STAGE 3 - Dataset 3: market locations, distances, transport cost, neighbours.
raw/markets_raw.csv (+ optional raw/distances_raw.csv) ->
interim/markets_clean.csv, interim/market_distances.csv, interim/market_neighbours.csv, reports/geo_report.json

Distance = provided road distance if available, otherwise straight-line (haversine) x ROAD_CIRCUITY.
Transport cost = distance x COST_PER_KM_PER_QUINTAL. BOTH factors are PLACEHOLDER assumptions in config.py.
Neighbours are chosen only among markets that survived stage 1 (so run stage 1 first).
"""
import numpy as np
import pandas as pd
import config
from common import read_raw, norm_name, save_csv, write_json


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2, dphi, dl = np.radians(lat1), np.radians(lat2), np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main():
    config.ensure_dirs()
    mk = read_raw(config.RAW_FILES["markets"], config.MARKET_COLUMNS, required=["market", "latitude", "longitude", "weather_station"])
    log = {"rows_raw": int(len(mk))}
    mk["market"], mk["weather_station"] = norm_name(mk["market"]), norm_name(mk["weather_station"])
    for c in ("latitude", "longitude"):
        mk[c] = pd.to_numeric(mk[c], errors="coerce")
    log["duplicate_markets_dropped"] = int(mk.duplicated("market").sum())
    mk = mk.drop_duplicates("market", keep="first")
    bad_coord = mk["latitude"].isna() | mk["longitude"].isna() | ~mk["latitude"].between(-90, 90) | ~mk["longitude"].between(-180, 180)
    log["markets_invalid_coordinates_dropped"] = list(mk.loc[bad_coord, "market"])
    mk = mk[~bad_coord].copy()
    la, lo = config.STUDY_BBOX["lat"], config.STUDY_BBOX["lon"]
    outside = ~(mk["latitude"].between(*la) & mk["longitude"].between(*lo))
    log["WARNING_markets_outside_study_bbox"] = list(mk.loc[outside, "market"])      # warning only
    kept = set(pd.read_csv(config.INTERIM_DIR / "price_arrival_clean.csv", usecols=["market"])["market"])
    log["markets_without_price_data"] = sorted(set(mk["market"]) - kept)
    log["price_markets_missing_from_market_table"] = sorted(kept - set(mk["market"]))
    mk = mk[mk["market"].isin(kept)].reset_index(drop=True)

    given = None
    p = config.RAW_DIR / config.RAW_FILES["distances"]
    if p.exists():
        given = read_raw(config.RAW_FILES["distances"], config.DISTANCE_COLUMNS, required=["from_market", "to_market", "distance_km"])
        given["from_market"], given["to_market"] = norm_name(given["from_market"]), norm_name(given["to_market"])
        given["distance_km"] = pd.to_numeric(given["distance_km"], errors="coerce")
        given = given.dropna(subset=["distance_km"])
        rev = given.rename(columns={"from_market": "to_market", "to_market": "from_market"})
        given = pd.concat([given, rev]).drop_duplicates(["from_market", "to_market"])[["from_market", "to_market", "distance_km"]]
        given = given.set_index(["from_market", "to_market"])["distance_km"].to_dict()

    rows = []
    for a in mk.itertuples():
        for b in mk.itertuples():
            if a.market == b.market:
                continue
            if given and (a.market, b.market) in given:
                km, src = given[(a.market, b.market)], "provided_road_distance"
            else:
                km, src = float(haversine_km(a.latitude, a.longitude, b.latitude, b.longitude)) * config.ROAD_CIRCUITY, "haversine_x_circuity"
            rows.append({"from_market": a.market, "to_market": b.market, "distance_km": km,
                         "cost_per_quintal": km * config.COST_PER_KM_PER_QUINTAL, "distance_source": src})
    dist = pd.DataFrame(rows)
    nb = (dist.sort_values(["from_market", "distance_km"]).groupby("from_market").head(config.N_NEIGHBOURS).copy())
    nb["rank"] = nb.groupby("from_market").cumcount()
    nb = nb.rename(columns={"from_market": "market", "to_market": "neighbour"})[["market", "rank", "neighbour", "distance_km", "cost_per_quintal", "distance_source"]]
    log.update({"markets_kept": int(len(mk)), "pairs": int(len(dist)), "distance_source_counts": dist["distance_source"].value_counts().to_dict(),
                "ASSUMPTIONS": {"road_circuity": config.ROAD_CIRCUITY, "cost_per_km_per_quintal_PLACEHOLDER": config.COST_PER_KM_PER_QUINTAL}})
    save_csv(mk, config.INTERIM_DIR / "markets_clean.csv")
    save_csv(dist, config.INTERIM_DIR / "market_distances.csv")
    save_csv(nb, config.INTERIM_DIR / "market_neighbours.csv")
    write_json(log, config.REPORTS_DIR / "geo_report.json")


if __name__ == "__main__":
    main()
