"""
Calculate standalone ARIMA validation RMSE and add it to existing val_scores.csv.
Uses the same feature-complete validation rows as Stage 9 for each feature set.
Does not retrain GRNN/RF/Stack or overwrite test predictions.
"""
import numpy as np
import pandas as pd
import config
from features import FEATURE_SETS, columns_for
from models import arima_one_step

VAL_PATH = config.RESULTS_DIR / "val_scores.csv"
DATA_PATH = config.PROCESSED_DIR / "model_dataset.csv"
MASTER_PATH = config.PROCESSED_DIR / "master_dataset.csv"
SPLIT_PATH = config.PROCESSED_DIR / "split_info.json"

def finite_rows(frame, columns):
    values = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return pd.Series(np.isfinite(values).all(axis=1), index=frame.index)

def main():
    val_scores = pd.read_csv(VAL_PATH)
    ds = pd.read_csv(DATA_PATH, parse_dates=["date", "target_date"])
    master = pd.read_csv(MASTER_PATH, parse_dates=["date"])
    split = pd.read_json(SPLIT_PATH, typ="series")
    if not {"market", "date", "target_date", "target", "split"}.issubset(ds.columns):
        raise ValueError("model_dataset.csv schema is incomplete")
    results = []
    for market in sorted(val_scores["market"].unique()):
        d = ds[ds.market == market].copy()
        tr_dates = pd.to_datetime(d.loc[d.split == "train", "target_date"]).dropna()
        if tr_dates.empty:
            print(f"{market}: no training dates; ARIMA validation unavailable")
            continue
        cutoff = tr_dates.max()
        price = (master[master.market == market].set_index("date")["price"]
                 .sort_index())
        price = pd.to_numeric(price, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        try:
            forecast, order = arima_one_step(price, cutoff)
        except Exception as exc:
            print(f"{market}: ARIMA failed: {type(exc).__name__}: {exc}")
            continue
        for fs, groups in FEATURE_SETS.items():
            rows = val_scores[(val_scores.market == market) &
                              (val_scores.feature_set == fs)]
            if rows.empty:
                continue
            cols = columns_for(groups, d.columns)
            if not cols or not all(c in d.columns for c in cols):
                continue
            va = d[d.split == "val"].copy()
            required = list(cols)
            if config.TARGET_MODE == "delta" and "price_lag0" not in required:
                required.append("price_lag0")
            va = va.loc[finite_rows(va, required + ["target"])].sort_values("target_date")
            y = pd.to_numeric(va["target"], errors="coerce").to_numpy(float)
            p = forecast.reindex(pd.to_datetime(va["target_date"])).to_numpy(float)
            if len(y) and len(y) == len(p) and np.isfinite(y).all() and np.isfinite(p).all():
                score = float(np.sqrt(np.mean((y - p) ** 2)))
                n = len(y)
            else:
                score, n = np.nan, len(y)
            results.append({"market": market, "feature_set": fs,
                            "arima_val_rmse": score, "arima_val_n": n,
                            "arima_order_validation": str(tuple(order))})
        print(f"{market}: ARIMA validation order {order}")
    add = pd.DataFrame(results)
    if add.empty:
        raise RuntimeError("No ARIMA validation scores were generated.")
    val_scores = val_scores.drop(columns=["arima_val_rmse", "arima_val_n",
                                          "arima_order_validation"], errors="ignore")
    val_scores = val_scores.merge(add, on=["market", "feature_set"], how="left",
                                  validate="one_to_one")
    val_scores.to_csv(VAL_PATH, index=False)
    print("\nUpdated:", VAL_PATH)
    print("Markets with ARIMA validation scores:",
          val_scores.loc[val_scores.arima_val_rmse.notna(), "market"].nunique())
    print(val_scores[["market", "feature_set", "arima_val_rmse", "arima_val_n"]]
          .to_string(index=False))

if __name__ == "__main__":
    main()
