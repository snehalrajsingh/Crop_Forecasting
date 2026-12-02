"""
STAGE 13 - Export deployment bundles using the current ARIMA-guarded policy.

Selection is read from arima_guarded_market_selection.csv (validation-only
selection). Stack bundles contain refitted GRNN/RF components and the
four-input convex weights learned in Stage 9. ARIMA bundles contain a
full-history fitted ARIMA result using the order selected in Stage 9.

This stage does not use test performance to choose models. It does not rerun
Stages 1-12 or alter their artifacts.
"""
import json
import warnings
import joblib
import numpy as np
import pandas as pd

import config
from common import write_json
from features import FEATURE_SETS, columns_for
from models import GRNN, make_rf


def finite_frame(frame, columns):
    vals = frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return np.isfinite(vals).all(axis=1)


def fit_arima(price, order):
    from statsmodels.tsa.arima.model import ARIMA
    series = pd.to_numeric(price, errors="coerce")
    series = series.replace([np.inf, -np.inf], np.nan).dropna().sort_index()
    if len(series) < 10:
        raise ValueError(f"ARIMA requires >=10 observed prices; got {len(series)}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ARIMA(series.to_numpy(dtype=float), order=tuple(order)).fit(), series


def main():
    config.ensure_dirs()
    ds = pd.read_csv(config.PROCESSED_DIR / "model_dataset.csv",
                     parse_dates=["date", "target_date"])
    master = pd.read_csv(config.PROCESSED_DIR / "master_dataset.csv",
                         parse_dates=["date"])
    with open(config.RESULTS_DIR / "tuning.json", encoding="utf-8") as f:
        tuning = json.load(f)
    selection_path = config.RESULTS_DIR / "arima_guarded_market_selection.csv"
    if not selection_path.exists():
        raise FileNotFoundError(
            "Missing arima_guarded_market_selection.csv. Run Stage 16 first."
        )
    selection = pd.read_csv(selection_path)
    required = {"market", "feature_set", "selected_model"}
    if required - set(selection.columns):
        raise ValueError(f"Guarded selection missing: {sorted(required-set(selection.columns))}")

    manifest = {
        "selection_policy": "arima_guarded_market_selection",
        "selection_source": str(selection_path),
        "selection_basis": "validation only; test metrics are not used for selection",
        "target_mode": config.TARGET_MODE,
        "models": {},
        "unavailable_markets": []
    }

    for row in selection.to_dict("records"):
        market = row["market"]
        chosen = str(row["selected_model"])
        market_rows = ds[ds.market == market].copy().sort_values("target_date")
        if market_rows.empty:
            manifest["unavailable_markets"].append({"market": market, "reason": "no_model_dataset_rows"})
            continue

        bundle = {
            "market": market,
            "selected_model": chosen,
            "selection_policy": "arima_guarded_market_selection",
            "target_mode": config.TARGET_MODE,
            "trained_through": str(market_rows.target_date.max().date()),
        }

        if chosen == "ARIMA":
            key = f"{market}|ARIMA"
            entry = tuning.get(key, {})
            order = entry.get("order")
            if not order:
                manifest["unavailable_markets"].append({"market": market, "reason": "missing_arima_order"})
                continue
            prices = master.loc[master.market == market].set_index("date")["price"]
            fitted, clean_series = fit_arima(prices, order)
            bundle.update({
                "model_type": "ARIMA",
                "arima_result": fitted,
                "arima_order": list(order),
                "arima_last_observed_date": str(clean_series.index.max().date()),
            })
            out_name = f"arima_{market}.joblib"

        elif chosen.startswith("Stack[") and chosen.endswith("]"):
            fs = chosen[len("Stack["):-1]
            if fs not in FEATURE_SETS:
                raise ValueError(f"Unknown selected feature set {fs!r} for {market}")
            key = f"{market}|{fs}"
            entry = tuning.get(key, {})
            if entry.get("stack_status") != "completed":
                manifest["unavailable_markets"].append({
                    "market": market, "reason": "selected_stack_not_completed_in_tuning",
                    "feature_set": fs
                })
                continue
            coeffs = entry.get("meta_coefficients")
            if not isinstance(coeffs, dict) or any(k not in coeffs for k in ("GRNN", "RF", "ARIMA", "Naive")):
                raise ValueError(f"Missing four-input convex weights in tuning for {key}")
            groups = FEATURE_SETS[fs]
            cols = columns_for(groups, market_rows.columns)
            cols = [c for c in cols if market_rows[c].notna().any()]
            if not cols:
                manifest["unavailable_markets"].append({"market": market, "reason": "no_features", "feature_set": fs})
                continue
            eligible = finite_frame(market_rows, cols + ["target"])
            train = market_rows.loc[eligible].copy()
            if len(train) < 13:
                manifest["unavailable_markets"].append({"market": market, "reason": "insufficient_complete_training_rows", "rows": int(len(train))})
                continue
            y = pd.to_numeric(train["target"], errors="coerce").to_numpy(float)
            if config.TARGET_MODE == "delta":
                offset = pd.to_numeric(train["price_lag0"], errors="coerce").to_numpy(float)
                y = y - offset
            grnn = GRNN(float(entry["grnn_bandwidth"])).fit(train[cols].astype(float), y)
            rf = make_rf(entry["rf_params"]).fit(train[cols].astype(float), y)
            prices = master.loc[master.market == market].set_index("date")["price"]
            arima_order = tuning.get(f"{market}|ARIMA", {}).get("order")
            if not arima_order:
                raise ValueError(f"Missing ARIMA order for stack's ARIMA component: {market}")
            arima_result, clean_series = fit_arima(prices, arima_order)
            bundle.update({
                "model_type": "StackedGRNNRF_ARIMA_Naive",
                "feature_set": fs,
                "feature_groups": list(groups),
                "columns": cols,
                "grnn_model": grnn,
                "rf_model": rf,
                "meta_coefficients": {k: float(v) for k, v in coeffs.items()},
                "arima_result": arima_result,
                "arima_order": list(arima_order),
                "arima_last_observed_date": str(clean_series.index.max().date()),
                "trained_rows": int(len(train)),
            })
            out_name = f"stack_{market}.joblib"
        else:
            manifest["unavailable_markets"].append({"market": market, "reason": f"unsupported_selected_model:{chosen}"})
            continue

        path = config.MODELS_DIR / out_name
        joblib.dump(bundle, path)
        manifest["models"][market] = {
            "selected_model": chosen,
            "artifact": out_name,
            "trained_through": bundle["trained_through"],
            "model_type": bundle["model_type"],
            "feature_set": bundle.get("feature_set"),
            "trained_rows": bundle.get("trained_rows"),
            "arima_order": bundle.get("arima_order"),
            "meta_coefficients": bundle.get("meta_coefficients"),
        }
        print(f"  exported {market}: {chosen} -> {path.name}")

    write_json(manifest, config.MODELS_DIR / "manifest.json")
    print(f"\nStage 13 complete: {len(manifest['models'])} exported, "
          f"{len(manifest['unavailable_markets'])} unavailable.")
    print("Selection policy: ARIMA-guarded, market-specific, validation-only.")


if __name__ == "__main__":
    main()
