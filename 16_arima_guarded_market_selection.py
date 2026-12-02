from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "data" / "results"
VAL_FILE = RESULTS / "val_scores.csv"
PRED_FILE = RESULTS / "predictions_test.csv"

MIN_GAIN = 0.05          # Require at least 5% validation RMSE gain for stacking
LOW_SAMPLE_N = 20
LOW_SAMPLE_MIN_GAIN = 0.10  # Require 10% gain when validation sample is small

val = pd.read_csv(VAL_FILE)
pred = pd.read_csv(PRED_FILE)

required = {"market", "feature_set", "stack_val_rmse", "arima_val_rmse", "n_validation"}
missing = required - set(val.columns)
if missing:
    raise ValueError(f"val_scores.csv is missing columns: {sorted(missing)}")

# Find the best stacking feature set for each market using validation data only.
val = val.copy()
val["stack_val_rmse"] = pd.to_numeric(val["stack_val_rmse"], errors="coerce")
val["arima_val_rmse"] = pd.to_numeric(val["arima_val_rmse"], errors="coerce")
val["n_validation"] = pd.to_numeric(val["n_validation"], errors="coerce")
val = val.dropna(subset=["stack_val_rmse", "arima_val_rmse", "n_validation"])

idx = val.groupby("market")["stack_val_rmse"].idxmin()
best_stack = val.loc[idx, [
    "market", "feature_set", "stack_val_rmse",
    "arima_val_rmse", "n_validation"
]].copy()

best_stack["stack_model"] = "Stack[" + best_stack["feature_set"].astype(str) + "]"
best_stack["required_gain_pct"] = np.where(
    best_stack["n_validation"] < LOW_SAMPLE_N,
    LOW_SAMPLE_MIN_GAIN * 100,
    MIN_GAIN * 100
)
best_stack["validation_gain_pct"] = (
    (best_stack["arima_val_rmse"] - best_stack["stack_val_rmse"])
    / best_stack["arima_val_rmse"].replace(0, np.nan) * 100
)

# Conservative ARIMA incumbent: stacking must clear a meaningful validation margin.
best_stack["selected_model"] = np.where(
    best_stack["validation_gain_pct"] >= best_stack["required_gain_pct"],
    best_stack["stack_model"],
    "ARIMA"
)
best_stack["selection_reason"] = np.where(
    best_stack["selected_model"].eq("ARIMA"),
    "ARIMA retained: stacking did not clear required validation gain",
    "Stacking selected: validation gain cleared required margin"
)

# Evaluate the fixed validation-based choices on test data; do not reselect on test.
rows = []
for _, r in best_stack.iterrows():
    market = r["market"]
    model = r["selected_model"]
    part = pred[(pred["market"] == market) & (pred["model"] == model)].copy()
    if part.empty:
        rows.append({
            "market": market, "selected_model": model,
            "n_test": 0, "ME": np.nan, "MAE": np.nan, "RMSE": np.nan,
            "test_status": "missing_test_predictions"
        })
        continue
    err = pd.to_numeric(part["y_pred"], errors="coerce") - pd.to_numeric(part["y_true"], errors="coerce")
    err = err.replace([np.inf, -np.inf], np.nan).dropna()
    rows.append({
        "market": market,
        "selected_model": model,
        "n_test": len(err),
        "ME": float(err.mean()) if len(err) else np.nan,
        "MAE": float(err.abs().mean()) if len(err) else np.nan,
        "RMSE": float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
        "test_status": "completed" if len(err) else "no_valid_test_rows"
    })

test = pd.DataFrame(rows)
selection = best_stack.merge(test.drop(columns=["selected_model"]), on="market", how="left")

# Aggregate selected system and global ARIMA on identical market/date rows.
chosen_frames = []
for _, r in selection.iterrows():
    market, model = r["market"], r["selected_model"]
    part = pred[(pred["market"] == market) & (pred["model"] == model)].copy()
    if not part.empty:
        chosen_frames.append(part[["market", "target_date", "y_true", "y_pred"]])

if not chosen_frames:
    raise RuntimeError("No selected-model test predictions found.")

chosen = pd.concat(chosen_frames, ignore_index=True)
arima = pred[pred["model"] == "ARIMA"][["market", "target_date", "y_true", "y_pred"]].copy()
common = chosen.merge(arima, on=["market", "target_date"], suffixes=("_selected", "_arima"))

def pooled_metrics(actual, forecast):
    e = forecast - actual
    nz = actual.abs() > 1e-12
    return {
        "n": len(e),
        "ME": e.mean(),
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MAPE_pct": (np.abs(e[nz] / actual[nz]).mean() * 100) if nz.any() else np.nan
    }

summary = pd.DataFrame([
    {"system": "ARIMA-guarded market-wise selection",
     **pooled_metrics(common["y_true_selected"], common["y_pred_selected"])},
    {"system": "ARIMA on same rows",
     **pooled_metrics(common["y_true_arima"], common["y_pred_arima"])}
])

selection.to_csv(RESULTS / "arima_guarded_market_selection.csv", index=False)
summary.to_csv(RESULTS / "arima_guarded_test_comparison.csv", index=False)

print("\nARIMA-GUARDED MARKET-WISE SELECTION (validation only)")
print(selection[[
    "market", "feature_set", "n_validation", "stack_val_rmse",
    "arima_val_rmse", "validation_gain_pct", "required_gain_pct",
    "selected_model", "n_test", "RMSE", "test_status"
]].round(2).to_string(index=False))
print("\nTEST COMPARISON ON IDENTICAL ROWS")
print(summary.round(2).to_string(index=False))
print("\nStacking markets selected:", int(selection["selected_model"].str.startswith("Stack[").sum()))
print("ARIMA markets selected:", int(selection["selected_model"].eq("ARIMA").sum()))
print("\nSaved:")
print(RESULTS / "arima_guarded_market_selection.csv")
print(RESULTS / "arima_guarded_test_comparison.csv")
