"""Small helpers shared by the numbered pipeline stages."""
import json, sys
import numpy as np
import pandas as pd
import config


def norm_name(s):
    """Normalise market / station names so the three datasets join: 'Bargarh Barapalli' -> 'bargarh_barapalli'."""
    return s.astype(str).str.strip().str.lower().str.replace(r"[\s\-]+", "_", regex=True)


def read_raw(filename, colmap, required, optional_dir=None):
    """Read a raw CSV, rename its columns to standard names via colmap, and fail loudly if something required is missing."""
    path = (optional_dir or config.RAW_DIR) / filename
    if not path.exists():
        sys.exit(f"[ERROR] Missing input file: {path}")
    df = pd.read_csv(path)
    inverse = {raw: std for std, raw in colmap.items()}
    df = df.rename(columns=inverse)
    missing = [c for c in required if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] {path.name} is missing required columns {missing}. Present: {list(df.columns)}. "
                 f"Edit the column mapping in config.py if your headers differ.")
    for std in colmap:
        if std not in df.columns:
            df[std] = np.nan
    return df[list(colmap)]


def full_calendar():
    return pd.date_range(config.START_DATE, config.END_DATE, freq="D")


def save_csv(df, path, index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=index)
    print(f"  wrote {path}  ({len(df):,} rows)")


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"  wrote {path}")



def load_predictions():
    """
    Read predictions_test.csv.

    Returns:
        preds[(market, model)]: finite predictions indexed by target_date
        actual[market]: genuine finite actual values indexed by target_date
        common[market]: dates where every model has a valid prediction
                        and the same valid actual value
    """
    p = pd.read_csv(
        config.RESULTS_DIR / "predictions_test.csv",
        parse_dates=["target_date"]
    )

    required = {"market", "model", "target_date", "y_pred", "y_true"}
    missing = required - set(p.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    p["y_pred"] = pd.to_numeric(p["y_pred"], errors="coerce")
    p["y_true"] = pd.to_numeric(p["y_true"], errors="coerce")

    # Duplicate records must be investigated, not silently discarded.
    duplicate_mask = p.duplicated(
        subset=["market", "model", "target_date"],
        keep=False
    )
    if duplicate_mask.any():
        duplicates = p.loc[duplicate_mask].sort_values(
            ["market", "model", "target_date"]
        )
        raise ValueError(
            "Duplicate market-model-date predictions found:\n"
            + duplicates.to_string(index=False)
        )

    p = p[
        np.isfinite(p["y_pred"]) &
        np.isfinite(p["y_true"])
    ].copy()

    preds, actual, common = {}, {}, {}

    for market, g in p.groupby("market"):
        model_dates = {}

        for model, gg in g.groupby("model"):
            s = gg.set_index("target_date")["y_pred"]
            preds[(market, model)] = s
            model_dates[model] = s.index

        if not model_dates:
            continue

        # Dates shared by every model available for this market.
        shared_dates = set.intersection(
            *(set(dates) for dates in model_dates.values())
        )

        # Verify actual values agree across models.
        actual_counts = g.groupby("target_date")["y_true"].nunique()
        consistent_dates = set(
            actual_counts[actual_counts == 1].index
        )

        valid_dates = sorted(shared_dates & consistent_dates)

        actual_series = (
            g.drop_duplicates("target_date")
             .set_index("target_date")["y_true"]
        )

        actual[market] = actual_series
        common[market] = pd.DatetimeIndex(valid_dates)

    return preds, actual, common



def load_neighbours():
    nb = pd.read_csv(config.INTERIM_DIR / "market_neighbours.csv")
    return {m: list(g.sort_values("rank")["neighbour"]) for m, g in nb.groupby("market")}, \
           {(r.market, r.neighbour): float(r.cost_per_quintal) for r in nb.itertuples()}
