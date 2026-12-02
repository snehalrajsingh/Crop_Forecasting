
"""
STAGE 3 - Market Geography, Distances and Neighbours

Inputs:
    data/raw/markets_raw.csv
    data/interim/price_arrival_clean.csv
    data/raw/distances_raw.csv (optional)

Outputs:
    data/interim/markets_clean.csv
    data/interim/market_distances.csv
    data/interim/market_neighbours.csv
    data/reports/geo_report.json

Policy:
    - The price dataset defines the 16-market forecasting universe.
    - Markets are never removed due to missing coordinates.
    - Geography is attached wherever valid metadata exists.
    - Distances are calculated only when both markets have valid coordinates.
    - Neighbours are selected only from valid distance records.
    - Distance and transport-cost assumptions remain explicitly labelled.
"""

import numpy as np
import pandas as pd

import config
from common import (
    read_raw,
    norm_name,
    save_csv,
    write_json,
)


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometres."""

    radius = 6371.0088

    p1 = np.radians(lat1)
    p2 = np.radians(lat2)

    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)

    a = (
        np.sin(dphi / 2) ** 2
        + np.cos(p1)
        * np.cos(p2)
        * np.sin(dlambda / 2) ** 2
    )

    a = np.clip(a, 0.0, 1.0)

    return 2 * radius * np.arcsin(np.sqrt(a))


def main():

    config.ensure_dirs()

    # --------------------------------------------------
    # 1. Load modelling markets from cleaned price data
    # --------------------------------------------------

    price = pd.read_csv(
        config.INTERIM_DIR / "price_arrival_clean.csv",
        usecols=["market"]
    )

    price_markets = sorted(
        set(norm_name(price["market"]).dropna())
    )

    if not price_markets:
        raise SystemExit(
            "[ERROR] No price markets found. "
            "Run Stage 1 successfully first."
        )

    # --------------------------------------------------
    # 2. Load geographic metadata
    # --------------------------------------------------

    mk = read_raw(
        config.RAW_FILES["markets"],
        config.MARKET_COLUMNS,
        required=["market"]
    )

    mk["market"] = norm_name(mk["market"])

    for col in (
        "district",
        "state",
        "weather_station"
    ):
        if col not in mk.columns:
            mk[col] = np.nan

    for col in ("latitude", "longitude"):
        if col not in mk.columns:
            mk[col] = np.nan

        mk[col] = pd.to_numeric(
            mk[col],
            errors="coerce"
        )

    mk = mk.dropna(
        subset=["market"]
    ).copy()

    # --------------------------------------------------
    # 3. Detect duplicate metadata
    # --------------------------------------------------

    duplicate_mask = mk.duplicated(
        "market",
        keep=False
    )

    duplicate_markets = sorted(
        mk.loc[duplicate_mask, "market"].unique().tolist()
    )

    if duplicate_markets:
        # Do not silently select conflicting metadata.
        # Identical duplicate rows can be safely collapsed.
        conflicting = []

        for market, group in mk.groupby("market"):

            if len(group) <= 1:
                continue

            compare_cols = [
                "district",
                "state",
                "latitude",
                "longitude",
                "weather_station"
            ]

            for col in compare_cols:
                values = group[col].dropna().astype(str).unique()

                if len(values) > 1:
                    conflicting.append(market)
                    break

        if conflicting:
            raise ValueError(
                "Conflicting geographic metadata for markets: "
                + ", ".join(sorted(set(conflicting)))
            )

    mk = mk.drop_duplicates(
        "market",
        keep="first"
    ).copy()

    # --------------------------------------------------
    # 4. Restrict registry to price markets
    # --------------------------------------------------

    metadata_markets = set(mk["market"])

    missing_metadata = sorted(
        set(price_markets) - metadata_markets
    )

    extra_metadata = sorted(
        metadata_markets - set(price_markets)
    )

    # Build one registry row for every price market.
    registry = pd.DataFrame({
        "market": price_markets
    })

    registry = registry.merge(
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
        validate="1:1"
    )

    # --------------------------------------------------
    # 5. Validate coordinates without deleting markets
    # --------------------------------------------------

    bad_coordinates = (
        registry["latitude"].isna()
        | registry["longitude"].isna()
        | ~registry["latitude"].between(-90, 90)
        | ~registry["longitude"].between(-180, 180)
    )

    invalid_coordinate_markets = sorted(
        registry.loc[
            bad_coordinates,
            "market"
        ].tolist()
    )

    registry["coordinates_available"] = ~bad_coordinates

    # Study bounding box is a warning, not a deletion rule.
    la = config.STUDY_BBOX["lat"]
    lo = config.STUDY_BBOX["lon"]

    outside_bbox = (
        registry["coordinates_available"]
        & (
            ~registry["latitude"].between(*la)
            | ~registry["longitude"].between(*lo)
        )
    )

    outside_bbox_markets = sorted(
        registry.loc[
            outside_bbox,
            "market"
        ].tolist()
    )

    # --------------------------------------------------
    # 6. Optional provided road distances
    # --------------------------------------------------

    given = {}

    distance_path = (
        config.RAW_DIR
        / config.RAW_FILES["distances"]
    )

    if distance_path.exists() and distance_path.stat().st_size > 0:

        distance_df = read_raw(
            config.RAW_FILES["distances"],
            config.DISTANCE_COLUMNS,
            required=[
                "from_market",
                "to_market",
                "distance_km"
            ]
        )

        distance_df["from_market"] = norm_name(
            distance_df["from_market"]
        )

        distance_df["to_market"] = norm_name(
            distance_df["to_market"]
        )

        distance_df["distance_km"] = pd.to_numeric(
            distance_df["distance_km"],
            errors="coerce"
        )

        valid_distance = (
            distance_df["from_market"].notna()
            & distance_df["to_market"].notna()
            & distance_df["distance_km"].notna()
            & (distance_df["distance_km"] > 0)
        )

        distance_df = distance_df[
            valid_distance
        ].copy()

        reverse = distance_df.rename(
            columns={
                "from_market": "to_market",
                "to_market": "from_market"
            }
        )

        distance_df = pd.concat(
            [distance_df, reverse],
            ignore_index=True
        )

        distance_df = distance_df.drop_duplicates(
            ["from_market", "to_market"],
            keep="first"
        )

        given = (
            distance_df.set_index(
                ["from_market", "to_market"]
            )["distance_km"]
            .to_dict()
        )

    # --------------------------------------------------
    # 7. Generate distances only for valid coordinates
    # --------------------------------------------------

    valid_geo = registry[
        registry["coordinates_available"]
    ].copy()

    distance_rows = []

    for a in valid_geo.itertuples():

        for b in valid_geo.itertuples():

            if a.market == b.market:
                continue

            key = (a.market, b.market)

            if key in given:

                distance = float(given[key])
                source = "provided_road_distance"

            else:

                distance = float(
                    haversine_km(
                        a.latitude,
                        a.longitude,
                        b.latitude,
                        b.longitude
                    )
                ) * config.ROAD_CIRCUITY

                source = "haversine_x_circuity"

            if not np.isfinite(distance) or distance <= 0:
                continue

            distance_rows.append({
                "from_market": a.market,
                "to_market": b.market,
                "distance_km": distance,
                "cost_per_quintal": (
                    distance
                    * config.COST_PER_KM_PER_QUINTAL
                ),
                "distance_source": source
            })

    distance_columns = [
        "from_market",
        "to_market",
        "distance_km",
        "cost_per_quintal",
        "distance_source"
    ]

    dist = pd.DataFrame(
        distance_rows,
        columns=distance_columns
    )

    # --------------------------------------------------
    # 8. Generate nearest neighbours
    # --------------------------------------------------

    neighbour_columns = [
        "market",
        "rank",
        "neighbour",
        "distance_km",
        "cost_per_quintal",
        "distance_source"
    ]

    if not dist.empty:

        nb = (
            dist.sort_values(
                ["from_market", "distance_km", "to_market"]
            )
            .groupby("from_market")
            .head(config.N_NEIGHBOURS)
            .copy()
        )

        nb["rank"] = (
            nb.groupby("from_market")
            .cumcount()
            + 1
        )

        nb = nb.rename(
            columns={
                "from_market": "market",
                "to_market": "neighbour"
            }
        )[neighbour_columns]

    else:

        nb = pd.DataFrame(
            columns=neighbour_columns
        )

    # --------------------------------------------------
    # 9. Coverage and integrity report
    # --------------------------------------------------

    markets_with_distances = set(
        dist["from_market"].unique()
    ) if not dist.empty else set()

    markets_without_distances = sorted(
        set(price_markets) - markets_with_distances
    )

    report = {
        "price_markets": len(price_markets),
        "markets_in_registry": int(len(registry)),
        "markets_retained": int(registry["market"].nunique()),
        "markets_dropped": [],
        "markets_missing_metadata": missing_metadata,
        "extra_metadata_markets_not_in_price_dataset": extra_metadata,
        "markets_invalid_coordinates": invalid_coordinate_markets,
        "markets_outside_study_bbox_warning": outside_bbox_markets,
        "markets_without_distance_records": markets_without_distances,
        "markets_with_neighbours": int(nb["market"].nunique()),
        "distance_pairs": int(len(dist)),
        "distance_source_counts": (
            dist["distance_source"].value_counts().to_dict()
            if not dist.empty else {}
        ),
        "assumptions": {
            "road_circuity": config.ROAD_CIRCUITY,
            "cost_per_km_per_quintal_placeholder": (
                config.COST_PER_KM_PER_QUINTAL
            ),
            "transport_cost_is_validated": False
        },
        "market_retention_policy": (
            "All markets present in the cleaned price dataset "
            "are retained regardless of missing geographic metadata."
        )
    }

    # --------------------------------------------------
    # 10. Save outputs
    # --------------------------------------------------

    save_csv(
        registry,
        config.INTERIM_DIR / "markets_clean.csv"
    )

    save_csv(
        dist,
        config.INTERIM_DIR / "market_distances.csv"
    )

    save_csv(
        nb,
        config.INTERIM_DIR / "market_neighbours.csv"
    )

    write_json(
        report,
        config.REPORTS_DIR / "geo_report.json"
    )

    print("\nSTAGE 3 COMPLETED")
    print("------------------------------")
    print(f"Price markets retained: {len(registry)}")
    print(f"Markets with valid coordinates: {len(valid_geo)}")
    print(f"Distance pairs generated: {len(dist)}")
    print(f"Markets with neighbours: {nb['market'].nunique()}")
    print(f"Markets without distances: {len(markets_without_distances)}")
    print("Markets dropped: 0")


if __name__ == "__main__":
    main()
