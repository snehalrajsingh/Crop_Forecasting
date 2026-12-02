"""
STAGE 11 - Market-wise model selection using validation data only.

Candidates per market:
ARIMA, Naive, GRNN, RF, and four-input Stack.
For GRNN/RF/Stack, the best eligible feature set is selected by validation RMSE.
The untouched test set is used only after selection.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RESULTS = Path("data/results")
VAL_FILE = RESULTS / "val_scores.csv"
TEST_FILE = RESULTS / "predictions_test.csv"

OUT_SELECTION = RESULTS / "market_wise_model_selection.csv"
OUT_TEST_PRED = RESULTS / "market_wise_test_predictions.csv"
OUT_METRICS = RESULTS / "selected_model_metrics.csv"
OUT_CANDIDATES = RESULTS / "all_models_validation_metrics.csv"
OUT_CONFIDENCE = RESULTS / "selection_confidence.csv"

MIN_VALIDATION_FOR_CONFIDENCE = 20
RMSE_TOL = 1e-10

def metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    e = y - p
    nz = y != 0
    return {
        "ME": float(np.mean(e)),
        "MAE": float(np.mean(np.abs(e))),
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAPE": float(np.mean(np.abs(e[nz] / y[nz])) * 100) if nz.any() else np.nan,
        "n_test_rows": int(len(y)),
    }

def main():
    if not VAL_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError("Run Stage 9 first; validation or test predictions are missing.")

    val = pd.read_csv(VAL_FILE)
    test = pd.read_csv(TEST_FILE, parse_dates=["target_date"])
    required = {"market", "feature_set", "grnn_val_rmse", "rf_val_rmse",
                "stack_val_rmse", "naive_val_rmse", "n_validation"}
    missing = required - set(val.columns)
    if missing:
        raise ValueError(f"val_scores.csv missing columns: {sorted(missing)}")
    required_test = {"market", "model", "target_date", "y_true", "y_pred"}
    if required_test - set(test.columns):
        raise ValueError(f"predictions_test.csv missing columns: {sorted(required_test - set(test.columns))}")

    # One candidate record per market/model/feature-set.
    candidate_rows = []
    for _, r in val.iterrows():
        m, fs = r["market"], r["feature_set"]
        n = int(r["n_validation"])
        for key, model_name, test_name in [
            ("grnn_val_rmse", "GRNN", f"GRNN[{fs}]"),
            ("rf_val_rmse", "RF", f"RF[{fs}]"),
            ("stack_val_rmse", "Stack", f"Stack[{fs}]"),
            ("naive_val_rmse", "Naive", "Naive"),
            ("arima_val_rmse", "ARIMA", "ARIMA"),
        ]:
            score = pd.to_numeric(pd.Series([r.get(key, np.nan)]), errors="coerce").iloc[0]
            if np.isfinite(score):
                candidate_rows.append({
                    "market": m, "candidate": model_name,
                    "feature_set": fs if model_name in {"GRNN", "RF", "Stack"} else "",
                    "test_model": test_name, "validation_RMSE": float(score),
                    "n_validation": n,
                })

    candidates = pd.DataFrame(candidate_rows)
    if candidates.empty:
        raise RuntimeError("No eligible validation candidates found.")
    # Naive and ARIMA may repeat across feature sets. Retain one score per
    # market/candidate; repeated values should agree, otherwise use lowest n/a.
    collapsed = []
    for (market, candidate), g in candidates.groupby(["market", "candidate"]):
        if candidate in {"Naive", "ARIMA"}:
            scores = g["validation_RMSE"].to_numpy(float)
            if np.max(scores) - np.min(scores) > 1e-6:
                # Different feature eligibility means compare on the largest
                # shared row count; exact common-row predictions are not saved.
                # Use the first feature-set row consistently and disclose it.
                chosen = g.sort_values(["n_validation", "feature_set"], ascending=[False, True]).iloc[0]
            else:
                chosen = g.iloc[0]
            collapsed.append(chosen.to_dict())
        else:
            collapsed.append(g.sort_values(["validation_RMSE", "feature_set"]).iloc[0].to_dict())
    candidate_best = pd.DataFrame(collapsed)
    candidate_best.to_csv(OUT_CANDIDATES, index=False)

    selection_rows, selected_prediction_frames, metric_rows, confidence_rows = [], [], [], []
    all_markets = sorted(val["market"].dropna().unique())
    for market in all_markets:
        c = candidate_best[candidate_best["market"] == market].copy()
        if c.empty:
            selection_rows.append({"market": market, "selected_candidate": "UNAVAILABLE",
                                   "selected_test_model": "", "validation_RMSE": np.nan,
                                   "n_validation": 0, "confidence": "no_eligible_candidate"})
            confidence_rows.append({"market": market, "n_validation": 0,
                                    "confidence": "no_eligible_candidate"})
            continue

        c = c.sort_values(["validation_RMSE", "candidate", "feature_set"])
        winner = c.iloc[0]
        # Deterministic tie-breaking is alphabetical after RMSE.
        n_val = int(winner["n_validation"])
        confidence = "low_validation_sample" if n_val < MIN_VALIDATION_FOR_CONFIDENCE else "adequate_validation_sample"
        selected_model = winner["test_model"]
        selection_rows.append({
            "market": market, "selected_candidate": winner["candidate"],
            "selected_feature_set": winner["feature_set"],
            "selected_test_model": selected_model,
            "validation_RMSE": float(winner["validation_RMSE"]),
            "n_validation": n_val, "confidence": confidence,
        })
        confidence_rows.append({"market": market, "n_validation": n_val,
                                "confidence": confidence})

        pred = test[(test["market"] == market) & (test["model"] == selected_model)].copy()
        pred = pred.dropna(subset=["y_true", "y_pred"])
        pred = pred[np.isfinite(pred["y_true"]) & np.isfinite(pred["y_pred"])]
        if pred.empty:
            metric_rows.append({"market": market, "selected_test_model": selected_model,
                                "test_status": "no_test_predictions", "n_test_rows": 0,
                                "ME": np.nan, "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan})
            continue
        pred["selected_model"] = selected_model
        selected_prediction_frames.append(pred)
        result = metrics(pred["y_true"], pred["y_pred"])
        result.update({"market": market, "selected_test_model": selected_model,
                       "test_status": "completed"})
        metric_rows.append(result)

    selection = pd.DataFrame(selection_rows)
    confidence = pd.DataFrame(confidence_rows)
    selected_metrics = pd.DataFrame(metric_rows)
    selected_predictions = (pd.concat(selected_prediction_frames, ignore_index=True)
                            if selected_prediction_frames else pd.DataFrame())

    selection.to_csv(OUT_SELECTION, index=False)
    confidence.to_csv(OUT_CONFIDENCE, index=False)
    selected_metrics.to_csv(OUT_METRICS, index=False)
    selected_predictions.to_csv(OUT_TEST_PRED, index=False)

    print("\nMARKET-WISE MODEL SELECTION (validation only)")
    print(selection.to_string(index=False))
    print("\nSELECTED MODELS - UNTOUCHED TEST PERFORMANCE")
    print(selected_metrics.to_string(index=False))
    print("\nSelected market count:", int((selection["selected_candidate"] != "UNAVAILABLE").sum()))
    print("Markets with low-confidence validation:", int((confidence["confidence"] == "low_validation_sample").sum()))
    print("\nSaved:")
    for p in [OUT_SELECTION, OUT_CANDIDATES, OUT_TEST_PRED, OUT_METRICS, OUT_CONFIDENCE]:
        print(p)

if __name__ == "__main__":
    main()
