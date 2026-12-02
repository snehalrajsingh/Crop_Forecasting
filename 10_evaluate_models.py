
"""STAGE 10 - Metrics, model-comparison table and graphs
(results slides: comparison table, bar graphs, actual vs predicted).

results/predictions_test.csv ->
results/metrics_by_market.csv, model_comparison.csv, figures/*.png

Metrics follow the base paper:
ME = mean(y - yhat), MAE, RMSE, MAPE(%).
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from common import load_predictions, save_csv
from evaluate import metrics


FIG = config.RESULTS_DIR / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)

    preds, actual, common = load_predictions()

    # --------------------------------------------------
    # Calculate metrics for each market and model
    # --------------------------------------------------
    rows = []

    for (m, model), s in preds.items():
        idx = common[m]

        rows.append({
            "market": m,
            "model": model,
            "n_test_days": len(idx),
            **metrics(actual[m].loc[idx], s.loc[idx])
        })

    met = pd.DataFrame(rows)

    save_csv(
        met,
        config.RESULTS_DIR / "metrics_by_market.csv"
    )

    # --------------------------------------------------
    # Model comparison
    # --------------------------------------------------
    comp = met.groupby("model")[[
        "ME", "MAE", "RMSE", "MAPE"
    ]].mean()

    comp["markets_scored"] = (
        met.groupby("model")["market"].nunique()
    )

    comp["test_rows_scored"] = (
        met.groupby("model")["n_test_days"].sum()
    )

    comp["markets_best_by_RMSE"] = (
        met.loc[
            met.groupby("market")["RMSE"].idxmin(),
            "model"
        ]
        .value_counts()
        .reindex(comp.index)
        .fillna(0)
        .astype(int)
    )

    naive_rmse = (
        comp.loc["Naive", "RMSE"]
        if "Naive" in comp.index
        else np.nan
    )

    if np.isfinite(naive_rmse) and naive_rmse != 0:
        comp["RMSE_vs_Naive_pct"] = (
            100 * (comp["RMSE"] - naive_rmse) / naive_rmse
        )
    else:
        comp["RMSE_vs_Naive_pct"] = np.nan

    comp = comp.sort_values("RMSE")

    save_csv(
        comp.reset_index(),
        config.RESULTS_DIR / "model_comparison.csv"
    )

    print(comp.round(2).to_string())

    # --------------------------------------------------
    # Model comparison bar graphs
    # --------------------------------------------------
    fig, axs = plt.subplots(
        1,
        3,
        figsize=(16, max(4, 0.35 * len(comp)))
    )

    for ax, col, color in zip(
        axs,
        ("RMSE", "MAE", "MAPE"),
        ("steelblue", "seagreen", "indianred")
    ):
        comp[col].sort_values(ascending=False).plot(
            kind="barh",
            ax=ax,
            color=color
        )

        ax.set_title(
            f"Mean {col} across markets"
            + (" (%)" if col == "MAPE" else " (Rs/quintal)")
        )

    fig.tight_layout()
    fig.savefig(
        FIG / "model_comparison_bars.png",
        dpi=110
    )
    plt.close(fig)

    # --------------------------------------------------
    # Select best non-Naive model
    # --------------------------------------------------
    candidates = (
        comp
        .drop(index="Naive", errors="ignore")
        .dropna(subset=["RMSE"])
    )

    if candidates.empty:
        raise SystemExit(
            "No non-Naive model has valid test metrics; "
            "inspect predictions and target coverage."
        )

    best = candidates.index[0]

    print("best non-naive model by mean RMSE:", best)

    # --------------------------------------------------
    # Actual vs predicted plots for available markets
    # --------------------------------------------------
    plotted = 0

    for m in sorted(actual):

        # Skip markets where the selected model has no predictions
        if (m, best) not in preds:
            continue

        idx = common[m]

        if len(idx) == 0:
            continue

        plt.figure(figsize=(11, 4))

        plt.plot(
            idx,
            actual[m].loc[idx],
            "k-",
            lw=1.6,
            label="Actual"
        )

        plt.plot(
            idx,
            preds[(m, best)].loc[idx],
            "-",
            lw=1.2,
            label=best
        )

        if (m, "Naive") in preds:
            plt.plot(
                idx,
                preds[(m, "Naive")].loc[idx],
                "--",
                lw=0.9,
                alpha=0.8,
                label="Naive"
            )

        plt.title(
            f"Actual vs predicted next-day price - "
            f"{m} (test period)"
        )

        plt.ylabel("Rs/quintal")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIG / f"actual_vs_predicted_{m}.png",
            dpi=110
        )

        plt.close()

        plotted += 1

        # Create plots for up to 3 available markets
        if plotted >= 3:
            break

    # --------------------------------------------------
    # Prepare data for scatter and residual plots
    # --------------------------------------------------
    valid_markets = [
        m for m in actual
        if (m, best) in preds and len(common[m]) > 0
    ]

    if not valid_markets:
        raise SystemExit(
            f"No markets have predictions for selected model: {best}"
        )

    ya = np.concatenate([
        actual[m].loc[common[m]].values
        for m in valid_markets
    ])

    yp = np.concatenate([
        preds[(m, best)].loc[common[m]].values
        for m in valid_markets
    ])

    # --------------------------------------------------
    # Actual vs predicted scatter plot
    # --------------------------------------------------
    plt.figure(figsize=(5.5, 5.5))

    plt.scatter(
        ya,
        yp,
        s=6,
        alpha=0.4
    )

    lim = [
        min(ya.min(), yp.min()),
        max(ya.max(), yp.max())
    ]

    plt.plot(
        lim,
        lim,
        "r--",
        lw=1
    )

    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"{best}: predicted vs actual")
    plt.tight_layout()

    plt.savefig(
        FIG / "predicted_vs_actual_scatter.png",
        dpi=110
    )

    plt.close()

    # --------------------------------------------------
    # Residual histogram
    # --------------------------------------------------
    residuals = ya - yp

    plt.figure(figsize=(6, 4))

    plt.hist(
        residuals,
        bins=40,
        color="slategray"
    )

    plt.axvline(0, color="r")

    plt.xlabel("Residual (actual - predicted)")
    plt.title(f"{best}: residuals")
    plt.tight_layout()

    plt.savefig(
        FIG / "residual_histogram.png",
        dpi=110
    )

    plt.close()

    print("figures in", FIG)


if __name__ == "__main__":
    main()
