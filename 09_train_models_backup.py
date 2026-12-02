
"""STAGE 9 - Train models on every feature set and predict the TEST period.

Models:
- Naive
- ARIMA (if statsmodels is installed)
- GRNN
- Random Forest
- Validation-weighted GRNN + RF blend

The blend uses validation RMSE to assign non-negative weights that sum to 1.
It has no learned intercept, preventing unstable extreme stack predictions.

Hyperparameters are tuned on validation data only.
Final base models are refit on train + validation.
The final feature set is chosen using validation RMSE, never test RMSE.
"""

import argparse
import json

import numpy as np
import pandas as pd

import config
from common import save_csv, write_json
from features import FEATURE_SETS, columns_for
from models import (
    GRNN,
    make_rf,
    tune_grnn,
    tune_rf,
    arima_available,
    arima_one_step,
)


def offset(df):
    """Return the target offset for level or delta forecasting."""
    if config.TARGET_MODE == "delta":
        return df["price_lag0"].values
    return 0.0


def blend_weights(grnn_rmse, rf_rmse):
    """
    Calculate stable validation-based blend weights.

    The lower-RMSE model receives the larger weight.
    Both weights are non-negative and sum to 1.
    No intercept is used.
    """
    g = max(float(grnn_rmse), 1e-8)
    r = max(float(rf_rmse), 1e-8)

    # Inverse-error weighting, normalized to sum to 1.
    g_inv = 1.0 / g
    r_inv = 1.0 / r
    total = g_inv + r_inv

    w_grnn = g_inv / total
    w_rf = r_inv / total

    return float(w_grnn), float(w_rf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-feature-set", default=None)
    ap.add_argument(
        "--markets",
        nargs="*",
        default=None,
        help="Restrict to these markets (e.g. start with 3-5)",
    )
    args = ap.parse_args()

    config.ensure_dirs()

    ds = pd.read_csv(
        config.PROCESSED_DIR / "model_dataset.csv",
        parse_dates=["date", "target_date"],
    )

    with open(config.PROCESSED_DIR / "split_info.json", encoding="utf-8") as f:
        info = json.load(f)

    last_train = pd.Timestamp(info["last_train_date"])

    markets = args.markets or sorted(ds["market"].unique())

    has_weather = (
        "rain_lag0" in ds.columns
        and ds["rain_lag0"].notna().any()
    )

    has_neigh = (
        "nb0_price_lag0" in ds.columns
        and ds["nb0_price_lag0"].notna().any()
    )

    sets = {
        k: v
        for k, v in FEATURE_SETS.items()
        if not (
            ("weather" in v and not has_weather)
            or ("neighbours" in v and not has_neigh)
        )
    }

    use_arima = arima_available()

    if not use_arima:
        print(
            "WARNING: statsmodels not installed -> "
            "ARIMA baseline skipped."
        )

    master = (
        pd.read_csv(
            config.PROCESSED_DIR / "master_dataset.csv",
            parse_dates=["date"],
        )
        if use_arima
        else None
    )

    pred_rows = []
    tuning = {}
    val_rows = []
    imp_rows = []

    for m in markets:
        d = ds[ds["market"] == m].copy()
        print(f"[{m}]")

        # -----------------------------------------------------
        # ARIMA baseline
        # -----------------------------------------------------
        if use_arima:
            price = (
                master[master["market"] == m]
                .set_index("date")["price"]
                .sort_index()
            )

            ap_pred, order = arima_one_step(price, last_train)
            ap_pred = ap_pred[ap_pred.index > last_train]

            actual = price.reindex(ap_pred.index)

            pred_rows.append(
                pd.DataFrame(
                    {
                        "market": m,
                        "model": "ARIMA",
                        "target_date": ap_pred.index,
                        "y_true": actual.values,
                        "y_pred": ap_pred.values,
                    }
                )
            )

            tuning[f"{m}|ARIMA"] = {"order": order}

        # -----------------------------------------------------
        # Train each feature set
        # -----------------------------------------------------
        for fs, groups in sets.items():

            cols = [
                c
                for c in columns_for(groups, d.columns)
                if d[c].notna().any()
            ]

            if not cols:
                print(f"  {fs}: no usable features, skipped")
                continue

            dd = d.dropna(subset=cols)

            tr = dd[dd["split"] == "train"].copy()
            va = dd[dd["split"] == "val"].copy()
            te = dd[dd["split"] == "test"].copy()

            if len(tr) < 20 or len(va) < 5 or len(te) == 0:
                print(
                    f"  {fs}: insufficient rows "
                    f"(train={len(tr)}, val={len(va)}, "
                    f"test={len(te)}), skipped"
                )
                continue

            # Train + validation for final refit
            trva = pd.concat([tr, va]).sort_values("target_date")

            # Target values (level or delta)
            t_tr = tr["target"].values - offset(tr)
            t_va = va["target"].values - offset(va)
            t_all = trva["target"].values - offset(trva)

            # -------------------------------------------------
            # Tune base models on validation only
            # -------------------------------------------------
            bw, g_val = tune_grnn(
                tr[cols],
                t_tr,
                va[cols],
                t_va,
            )

            rf_p, rf_val = tune_rf(
                tr[cols],
                t_tr,
                va[cols],
                t_va,
            )

            # -------------------------------------------------
            # Stable blend weights
            # -------------------------------------------------
            w_grnn, w_rf = blend_weights(g_val, rf_val)

            # -------------------------------------------------
            # Refit base models on train + validation
            # -------------------------------------------------
            grnn = GRNN(bw).fit(
                trva[cols],
                t_all,
            )

            rf = make_rf(rf_p).fit(
                trva[cols],
                t_all,
            )

            # Store tuning details.
            # Keep the "stack_weights" key for compatibility
            # with the existing tuning.json format.
            tuning[f"{m}|{fs}"] = {
                "grnn_bandwidth": float(bw),
                "rf_params": rf_p,
                "stack_weights": {
                    "GRNN": w_grnn,
                    "RF": w_rf,
                    "intercept": 0.0,
                },
                "blend_method": "validation_inverse_rmse",
                "grnn_val_rmse": float(g_val),
                "rf_val_rmse": float(rf_val),
                "n_features": len(cols),
            }

            val_rows.append(
                {
                    "market": m,
                    "feature_set": fs,
                    "grnn_val_rmse": g_val,
                    "rf_val_rmse": rf_val,
                    "best_val_rmse": min(g_val, rf_val),
                    "blend_grnn_weight": w_grnn,
                    "blend_rf_weight": w_rf,
                }
            )

            # -------------------------------------------------
            # Predict test set
            # -------------------------------------------------
            g_pred = grnn.predict(te[cols])
            r_pred = rf.predict(te[cols])

            # Convex blend: no intercept, weights sum to 1
            blend_pred = (
                w_grnn * g_pred
                + w_rf * r_pred
            )

            # Convert delta predictions back to price levels
            g_pred = g_pred + offset(te)
            r_pred = r_pred + offset(te)
            blend_pred = blend_pred + offset(te)

            pred_rows.append(
                pd.DataFrame(
                    {
                        "market": m,
                        "model": f"GRNN[{fs}]",
                        "target_date": te["target_date"].values,
                        "y_true": te["target"].values,
                        "y_pred": g_pred,
                    }
                )
            )

            pred_rows.append(
                pd.DataFrame(
                    {
                        "market": m,
                        "model": f"RF[{fs}]",
                        "target_date": te["target_date"].values,
                        "y_true": te["target"].values,
                        "y_pred": r_pred,
                    }
                )
            )

            # Keep Stack label so existing evaluation scripts
            # continue to work. This is now a stable weighted blend.
            pred_rows.append(
                pd.DataFrame(
                    {
                        "market": m,
                        "model": f"Stack[{fs}]",
                        "target_date": te["target_date"].values,
                        "y_true": te["target"].values,
                        "y_pred": blend_pred,
                    }
                )
            )

            # Naive baseline: tomorrow = today's observed price
            if fs == "A_lags_only":
                pred_rows.append(
                    pd.DataFrame(
                        {
                            "market": m,
                            "model": "Naive",
                            "target_date": te["target_date"].values,
                            "y_true": te["target"].values,
                            "y_pred": te["price_lag0"].values,
                        }
                    )
                )

            # Feature importance from the richest available set
            if fs == list(sets)[-1]:
                imp_rows += [
                    {
                        "market": m,
                        "feature_set": fs,
                        "feature": c,
                        "rf_importance": v,
                    }
                    for c, v in zip(
                        cols,
                        rf.feature_importances_,
                    )
                ]

    # ---------------------------------------------------------
    # Save outputs
    # ---------------------------------------------------------
    if not pred_rows:
        raise RuntimeError(
            "No predictions were generated. Check Stage 8 splits "
            "and Stage 9 row thresholds."
        )

    predictions = pd.concat(
        pred_rows,
        ignore_index=True,
    )

    save_csv(
        predictions,
        config.RESULTS_DIR / "predictions_test.csv",
    )

    write_json(
        tuning,
        config.RESULTS_DIR / "tuning.json",
    )

    val = pd.DataFrame(val_rows)

    save_csv(
        val,
        config.RESULTS_DIR / "val_scores.csv",
    )

    imp = pd.DataFrame(imp_rows)

    if not imp.empty:
        imp_summary = (
            imp.groupby(
                ["feature_set", "feature"],
                as_index=False,
            )["rf_importance"]
            .mean()
            .sort_values(
                "rf_importance",
                ascending=False,
            )
        )
    else:
        imp_summary = pd.DataFrame(
            columns=[
                "feature_set",
                "feature",
                "rf_importance",
            ]
        )

    save_csv(
        imp_summary,
        config.RESULTS_DIR / "feature_importance.csv",
    )

    # Select final feature set by validation RMSE
    by_fs = val.groupby("feature_set")["best_val_rmse"].mean()

    if by_fs.empty:
        raise RuntimeError(
            "No validation scores were produced."
        )

    final_fs = args.final_feature_set or by_fs.idxmin()

    if final_fs not in by_fs.index:
        raise ValueError(
            f"Requested final feature set '{final_fs}' "
            f"was not evaluated. Available: {list(by_fs.index)}"
        )

    write_json(
        {
            "final_feature_set": final_fs,
            "mean_val_rmse_by_feature_set": by_fs.to_dict(),
            "markets": markets,
            "target_mode": config.TARGET_MODE,
            "arima_run": use_arima,
            "ensemble_method": "validation_inverse_rmse_blend",
        },
        config.RESULTS_DIR / "final_choice.json",
    )

    print(
        "wrote",
        config.RESULTS_DIR / "predictions_test.csv",
        f"({len(predictions):,} rows)",
    )

    print(
        "mean validation RMSE by feature set:\n",
        by_fs.round(2).to_string(),
        "\nfinal feature set:",
        final_fs,
    )


if __name__ == "__main__":
    main()
