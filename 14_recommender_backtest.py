"""
STAGE 14 - Out-of-sample recommendation backtest using the current
ARIMA-guarded market-specific model selection.

Each market's forecast is taken from the model selected by validation in
arima_guarded_market_selection.csv. Test actuals are used only to evaluate
recommendations, never to choose a model or destination.
Transport costs remain the documented illustrative assumptions in config.
Markets/candidate sets with insufficient overlapping data are reported.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from common import load_neighbours, save_csv


def metrics_for_gain(gain, chosen, home):
    return {
        "days": int(len(gain)),
        "mean_gain_Rs_per_quintal": float(gain.mean()) if len(gain) else np.nan,
        "pct_days_switch": float(100 * (chosen != home).mean()) if len(gain) else np.nan,
        "pct_days_better_than_home": float(100 * (gain > 0).mean()) if len(gain) else np.nan,
        "pct_days_worse_than_home": float(100 * (gain < 0).mean()) if len(gain) else np.nan,
    }


def main():
    results = config.RESULTS_DIR
    pred_path = results / "predictions_test.csv"
    selection_path = results / "arima_guarded_market_selection.csv"
    if not pred_path.exists() or not selection_path.exists():
        raise FileNotFoundError("Run Stages 9 and 16 before Stage 14.")

    pred = pd.read_csv(pred_path, parse_dates=["target_date"])
    selection = pd.read_csv(selection_path)
    required = {"market", "model", "target_date", "y_true", "y_pred"}
    if required - set(pred.columns):
        raise ValueError(f"predictions_test.csv missing {sorted(required-set(pred.columns))}")
    if {"market", "selected_model"} - set(selection.columns):
        raise ValueError("Guarded selection file requires market and selected_model.")
    if pred.duplicated(["market", "model", "target_date"]).any():
        raise ValueError("Duplicate market/model/target_date rows in predictions_test.csv")

    for c in ("y_true", "y_pred"):
        pred[c] = pd.to_numeric(pred[c], errors="coerce")
    pred = pred[np.isfinite(pred.y_true) & np.isfinite(pred.y_pred)].copy()

    selected = pred.merge(
        selection[["market", "selected_model"]].drop_duplicates("market"),
        left_on=["market", "model"], right_on=["market", "selected_model"],
        how="inner", validate="many_to_one"
    )
    if selected.empty:
        raise ValueError("No test predictions match the guarded market selections.")

    # One selected forecast and one genuine observed actual per market/date.
    if selected.duplicated(["market", "target_date"]).any():
        raise ValueError("More than one selected forecast per market/date.")
    forecast = {}
    actual = {}
    for market, g in selected.groupby("market"):
        g = g.sort_values("target_date").set_index("target_date")
        forecast[market] = g.y_pred
        actual[market] = g.y_true

    neighbours, costs = load_neighbours()
    all_markets = sorted(selection.market.astype(str).unique())
    rows = []
    cost_note = (
        "ILLUSTRATIVE ONLY: transport costs are placeholder assumptions; "
        "gains are not validated commercial profit."
    )

    for home in all_markets:
        if home not in actual:
            rows.append({
                "home_market": home, "strategy": "ARIMA-guarded selected model",
                "days": 0, "mean_gain_Rs_per_quintal": np.nan,
                "pct_days_switch": np.nan, "pct_days_better_than_home": np.nan,
                "pct_days_worse_than_home": np.nan, "status": "home_market_no_selected_test_predictions",
                "candidate_markets": "", "transport_cost_status": "PLACEHOLDER_ASSUMPTIONS",
                "interpretation_note": cost_note
            })
            continue

        candidates = [home]
        candidates.extend(m for m in neighbours.get(home, [])
                          if m in actual and m != home)
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) < 2:
            rows.append({
                "home_market": home, "strategy": "ARIMA-guarded selected model",
                "days": 0, "mean_gain_Rs_per_quintal": np.nan,
                "pct_days_switch": np.nan, "pct_days_better_than_home": np.nan,
                "pct_days_worse_than_home": np.nan, "status": "no_neighbour_with_selected_forecast",
                "candidate_markets": ";".join(candidates),
                "transport_cost_status": "PLACEHOLDER_ASSUMPTIONS",
                "interpretation_note": cost_note
            })
            continue

        missing_cost = [(home, m) for m in candidates[1:] if (home, m) not in costs]
        if missing_cost:
            rows.append({
                "home_market": home, "strategy": "ARIMA-guarded selected model",
                "days": 0, "mean_gain_Rs_per_quintal": np.nan,
                "pct_days_switch": np.nan, "pct_days_better_than_home": np.nan,
                "pct_days_worse_than_home": np.nan, "status": "missing_transport_cost:" + str(missing_cost),
                "candidate_markets": ";".join(candidates),
                "transport_cost_status": "PLACEHOLDER_ASSUMPTIONS",
                "interpretation_note": cost_note
            })
            continue

        # Fair comparison dates: every candidate has both a selected forecast and
        # an observed target price. No missing target is filled or interpolated.
        dates = set(forecast[home].index) & set(actual[home].index)
        for m in candidates[1:]:
            dates &= set(forecast[m].index) & set(actual[m].index)
        dates = pd.DatetimeIndex(sorted(dates))
        if len(dates) == 0:
            rows.append({
                "home_market": home, "strategy": "ARIMA-guarded selected model",
                "days": 0, "mean_gain_Rs_per_quintal": np.nan,
                "pct_days_switch": np.nan, "pct_days_better_than_home": np.nan,
                "pct_days_worse_than_home": np.nan, "status": "no_common_observed_test_dates",
                "candidate_markets": ";".join(candidates),
                "transport_cost_status": "PLACEHOLDER_ASSUMPTIONS",
                "interpretation_note": cost_note
            })
            continue

        costs_by_market = {home: 0.0}
        costs_by_market.update({m: float(costs[(home, m)]) for m in candidates[1:]})
        predicted_net = pd.DataFrame({
            m: forecast[m].reindex(dates) - costs_by_market[m] for m in candidates
        }, index=dates)
        actual_net = pd.DataFrame({
            m: actual[m].reindex(dates) - costs_by_market[m] for m in candidates
        }, index=dates)

        chosen = predicted_net.idxmax(axis=1)
        realised = pd.Series(
            [actual_net.loc[d, m] for d, m in chosen.items()], index=dates
        )
        home_actual = actual_net[home]
        gain = realised - home_actual
        stats = metrics_for_gain(gain, chosen, home)
        rows.append({
            "home_market": home,
            "strategy": "ARIMA-guarded selected model",
            **stats,
            "status": "completed",
            "candidate_markets": ";".join(candidates),
            "transport_cost_status": "PLACEHOLDER_ASSUMPTIONS",
            "interpretation_note": cost_note,
        })

        # Perfect-foresight oracle remains a separate, non-deployable benchmark.
        oracle_market = actual_net.idxmax(axis=1)
        oracle_realised = pd.Series(
            [actual_net.loc[d, m] for d, m in oracle_market.items()], index=dates
        )
        oracle_gain = oracle_realised - home_actual
        oracle_stats = metrics_for_gain(oracle_gain, oracle_market, home)
        rows.append({
            "home_market": home,
            "strategy": "Oracle (perfect foresight)",
            **oracle_stats,
            "status": "completed",
            "candidate_markets": ";".join(candidates),
            "transport_cost_status": "PLACEHOLDER_ASSUMPTIONS",
            "interpretation_note": "Non-deployable upper bound. " + cost_note,
        })

    backtest = pd.DataFrame(rows)
    save_csv(backtest, results / "backtest_by_market.csv")

    completed = backtest[backtest.status == "completed"]
    summary = (completed.groupby("strategy")[
        ["mean_gain_Rs_per_quintal", "pct_days_switch",
         "pct_days_better_than_home", "pct_days_worse_than_home"]
    ].mean().reset_index())
    summary["transport_cost_status"] = "PLACEHOLDER_ASSUMPTIONS"
    summary["interpretation_note"] = cost_note
    save_csv(summary, results / "backtest_summary.csv")

    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    practical = summary[summary.strategy != "Oracle (perfect foresight)"]
    if not practical.empty:
        ax = practical.set_index("strategy")["mean_gain_Rs_per_quintal"].plot(
            kind="barh", figsize=(8, 4)
        )
        ax.set_xlabel("Mean gain vs selling at home (Rs/quintal)")
        ax.set_title("Recommendation backtest - ARIMA-guarded selections")
        plt.tight_layout()
        plt.savefig(figures / "backtest_gain.png", dpi=150)
        plt.close()

    print("\nSTAGE 14 SUMMARY")
    print(summary.round(2).to_string(index=False))
    print("\nMarket statuses:")
    print(backtest[backtest.strategy == "ARIMA-guarded selected model"][
        ["home_market", "days", "status", "candidate_markets"]
    ].to_string(index=False))
    print("\nStage 14 complete. Missing/insufficient markets are retained with status.")


if __name__ == "__main__":
    main()
