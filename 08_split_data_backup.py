
"""STAGE 8 - Market-specific chronological train/validation split.

Test period remains global and unchanged.
Each market gets validation from its own latest observed
pre-test target rows.

features_all.csv -> model_dataset.csv, split_info.json,
and split_summary.csv
"""

import numpy as np
import pandas as pd
import config
from common import save_csv, write_json


def main():
    f = pd.read_csv(
        config.PROCESSED_DIR / "features_all.csv",
        parse_dates=["date", "target_date"]
    )

    # Global calendar cutoff for the final test period
    cal = pd.date_range(
        config.START_DATE,
        config.END_DATE,
        freq="D"
    )

    split_idx = int(len(cal) * (1 - config.TEST_FRAC))

    last_train_date = cal[split_idx - 1]
    test_start_date = cal[split_idx]

    # Only rows with real target prices are eligible
    lab = f[f["target"].notna()].copy()

    lab["split"] = ""

    # Keep the final test period fixed for every market
    is_test = lab["target_date"] > last_train_date

    lab.loc[is_test, "split"] = "test"

    # Split each market's observed pre-test rows separately
    pretest = lab.loc[~is_test]

    for market, group in pretest.groupby("market"):

        group = group.sort_values("target_date")

        n = len(group)

        # Aim for VAL_FRAC validation observations,
        # with at least 5 for tuning.
        n_val = max(
            5,
            int(np.ceil(n * config.VAL_FRAC))
        )

        # Keep at least 20 observed rows for training.
        n_val = min(n_val, max(0, n - 20))

        if n_val == 0:
            print(
                f"WARNING: {market} has only {n} "
                "pre-test observations; no validation split."
            )
            lab.loc[group.index, "split"] = "train"
            continue

        val_indices = group.tail(n_val).index
        train_indices = group.index.difference(val_indices)

        lab.loc[train_indices, "split"] = "train"
        lab.loc[val_indices, "split"] = "val"

    # Check every row received a split label
    if (lab["split"] == "").any():
        raise ValueError("Some rows have no split label.")

    # Save model dataset
    save_csv(
        lab,
        config.PROCESSED_DIR / "model_dataset.csv"
    )

    # Split summary by market
    summ = (
        lab.groupby(["market", "split"])["target_date"]
        .agg(["count", "min", "max"])
        .reset_index()
    )

    save_csv(
        summ,
        config.REPORTS_DIR / "split_summary.csv"
    )

    # Global split information
    info = {
        "last_train_date": str(last_train_date.date()),
        "test_start": str(test_start_date.date()),
        "test_end": str(cal[-1].date()),
        "validation_method": (
            "market-specific latest observed pre-test rows"
        ),
        "validation_fraction": config.VAL_FRAC,
        "minimum_validation_rows": 5,
        "minimum_training_rows": 20,
        "rows": lab["split"].value_counts().to_dict(),
        "test_days": int(len(cal) - split_idx)
    }

    write_json(
        info,
        config.PROCESSED_DIR / "split_info.json"
    )

    print("\nSplit information:")
    print(info)

    print("\nObserved target rows by market and split:")
    counts = (
        lab.groupby(["market", "split"])
        .size()
        .unstack(fill_value=0)
    )

    print(counts.to_string())


if __name__ == "__main__":
    main()

