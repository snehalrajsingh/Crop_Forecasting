from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "data" / "results"
SELECTED_FILE = RESULTS / "market_wise_test_predictions.csv"
ALL_FILE = RESULTS / "predictions_test.csv"

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    return pd.read_csv(path)

def find_col(df, choices, description):
    for c in choices:
        if c in df.columns:
            return c
    raise ValueError(
        f"Could not identify {description}. Available columns: {list(df.columns)}"
    )

def clean_predictions(df, model_label=None):
    market = find_col(df, ["market"], "market column")
    date = find_col(df, ["target_date", "date"], "target date column")
    actual = find_col(df, ["y_true", "actual", "actual_price"], "actual price column")
    pred = find_col(df, ["y_pred", "prediction", "predicted", "selected_y_pred"], "prediction column")
    out = df[[market, date, actual, pred]].copy()
    out.columns = ["market", "target_date", "y_true", "y_pred"]
    out["market"] = out["market"].astype(str).str.strip().str.lower()
    out["target_date"] = pd.to_datetime(out["target_date"], errors="coerce")
    out["y_true"] = pd.to_numeric(out["y_true"], errors="coerce")
    out["y_pred"] = pd.to_numeric(out["y_pred"], errors="coerce")
    out = out.dropna(subset=["market", "target_date", "y_true", "y_pred"])
    if model_label:
        out["model"] = model_label
    return out

def metrics(df):
    err = df["y_pred"].to_numpy() - df["y_true"].to_numpy()
    actual = df["y_true"].to_numpy()
    nonzero = np.abs(actual) > 1e-12
    return {
        "n_test_rows": len(df),
        "ME": float(np.mean(err)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_pct": float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100) if nonzero.any() else np.nan,
    }

selected_raw = read_csv(SELECTED_FILE)
all_raw = read_csv(ALL_FILE)

# Keep only the chosen model's predictions for each market.
selected = clean_predictions(selected_raw, "Market-wise selected")
selected_keys = selected[["market", "target_date"]].drop_duplicates()
if selected.duplicated(["market", "target_date"]).any():
    selected = selected.drop_duplicates(["market", "target_date"], keep="last")

# Baseline predictions from the complete Stage 9 test prediction file.
model_col = find_col(all_raw, ["model"], "model name column")
baselines = []
for name in ["ARIMA", "Naive", "Stack[A_lags_only]"]:
    part = all_raw[all_raw[model_col].astype(str).str.strip() == name]
    if part.empty:
        print(f"WARNING: baseline not found: {name}")
        continue
    baselines.append(clean_predictions(part, name))

# Compare on the exact same market/date rows available for all four systems.
systems = [selected] + baselines
common = selected_keys.copy()
for frame in baselines:
    common = common.merge(
        frame[["market", "target_date"]].drop_duplicates(),
        on=["market", "target_date"], how="inner"
    )

if common.empty:
    raise RuntimeError("No common market/date rows across selected system and baselines.")

selected_common = selected.merge(common, on=["market", "target_date"], how="inner")
rows = [{"system": "Market-wise selected", **metrics(selected_common)}]

for frame in baselines:
    part = frame.merge(common, on=["market", "target_date"], how="inner")
    rows.append({"system": str(part["model"].iloc[0]), **metrics(part)})

summary = pd.DataFrame(rows)
summary.to_csv(RESULTS / "overall_test_comparison.csv", index=False)

# Per-market metrics for the selected system on the same common dates.
per_market = []
for market, group in selected_common.groupby("market"):
    per_market.append({"market": market, **metrics(group)})
pd.DataFrame(per_market).to_csv(RESULTS / "selected_system_test_metrics_by_market.csv", index=False)

print("\nOVERALL TEST COMPARISON (same market/date rows)")
print(summary.to_string(index=False))
print(f"\nCommon test rows: {len(common)}")
print(f"Markets represented: {selected_common['market'].nunique()}")
print("\nSaved:")
print(RESULTS / "overall_test_comparison.csv")
print(RESULTS / "selected_system_test_metrics_by_market.csv")
