
"""
STAGE 8 - Market-specific chronological train/validation split.

The global test period is fixed and identical for all markets.
Each market receives validation from its latest observed pre-test
target rows.

All markets remain represented in coverage reports.
Only genuine, finite target observations enter model_dataset.csv.

Outputs:
    processed/model_dataset.csv
    processed/split_info.json
    reports/split_summary.csv
    reports/split_market_coverage.csv
"""

import numpy as np
import pandas as pd

import config
from common import save_csv, write_json


def main():
    feature_path = config.PROCESSED_DIR / "features_all.csv"

    f = pd.read_csv(
        feature_path,
        parse_dates=["date", "target_date"]
    )

    required = ["market", "date", "target_date", "target"]

    missing = [c for c in required if c not in f.columns]

    if missing:
        raise ValueError(
            f"Feature dataset is missing required columns: {missing}"
        )

    # Validate market identifiers and dates before splitting.
    if f["market"].isna().any():
       raise ValueError(
        "Missing market identifiers found in features_all.csv."
        )

    if f["date"].isna().any() or f["target_date"].isna().any():
        raise ValueError(
        "Invalid or missing dates found in features_all.csv."
        )

    expected_target_dates = f["date"] + pd.Timedelta(days=1)

    if not f["target_date"].eq(expected_target_dates).all():
        raise ValueError(
        "Target-date alignment error: every target_date "
        "must be exactly one day after date."
        )

    # Preserve the complete market universe independently
    # of whether a market has usable target observations.
    markets = sorted(f["market"].dropna().unique())

    if not markets:
        raise ValueError("No markets found in features_all.csv.")

    # ---------------------------------------------------------
    # 1. Fixed global chronological test period
    # ---------------------------------------------------------

    cal = pd.date_range(
        config.START_DATE,
        config.END_DATE,
        freq="D"
    )

    if len(cal) < 2:
        raise ValueError("Study calendar is too short to split.")

    split_idx = int(
        len(cal) * (1 - config.TEST_FRAC)
    )

    split_idx = min(max(split_idx, 1), len(cal) - 1)

    last_train_date = cal[split_idx - 1]
    test_start_date = cal[split_idx]
    test_end_date = cal[-1]

    # ---------------------------------------------------------
    # 2. Retain only genuine, finite target observations
    # ---------------------------------------------------------

    f["target"] = pd.to_numeric(
        f["target"], errors="coerce"
    )

    finite_target = (
        f["target"].notna()
        & np.isfinite(f["target"])
    )

    lab = f.loc[finite_target].copy()

    lab["split"] = ""

    # Target date determines the chronological split.
    is_test = lab["target_date"] >= test_start_date

    lab.loc[is_test, "split"] = "test"

    # ---------------------------------------------------------
    # 3. Market-specific validation split
    # ---------------------------------------------------------

    pretest = lab.loc[~is_test]

    market_split_details = {}

    for market in markets:

        group = (
            pretest[pretest["market"] == market]
            .sort_values("target_date")
        )

        n = len(group)

        n_val = max(
            5,
            int(np.ceil(n * config.VAL_FRAC))
        )

        # Preserve at least 20 training observations where possible.
        n_val = min(
            n_val,
            max(0, n - 20)
        )

        if n_val == 0:
            if n > 0:
                lab.loc[group.index, "split"] = "train"

            market_split_details[market] = {
                "pretest_observations": int(n),
                "train_observations": int(n),
                "validation_observations": 0,
                "status": (
                    "insufficient_pretest_observations_for_validation"
                    if n > 0 else
                    "no_pretest_target_observations"
                )
            }

            continue

        val_indices = group.tail(n_val).index
        train_indices = group.index.difference(val_indices)

        lab.loc[train_indices, "split"] = "train"
        lab.loc[val_indices, "split"] = "val"

        market_split_details[market] = {
            "pretest_observations": int(n),
            "train_observations": int(len(train_indices)),
            "validation_observations": int(len(val_indices)),
            "status": "split_created"
        }

    # Every labelled row must have exactly one split.
    if (lab["split"] == "").any():
        raise AssertionError(
            "Some labelled rows did not receive a split."
        )

    if not lab["split"].isin(["train", "val", "test"]).all():
        raise AssertionError("Unexpected split label detected.")

    # ---------------------------------------------------------
    # 4. Save supervised model dataset
    # ---------------------------------------------------------

    save_csv(
        lab,
        config.PROCESSED_DIR / "model_dataset.csv"
    )

    # ---------------------------------------------------------
    # 5. Complete market-by-split summary
    # ---------------------------------------------------------

    split_counts = (
        lab.groupby(["market", "split"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=markets,
            columns=["train", "val", "test"],
            fill_value=0
        )
    )

    split_counts.index.name = "market"

    summary = split_counts.reset_index()

    summary["total_observed_targets"] = (
        summary["train"]
        + summary["val"]
        + summary["test"]
    )

    save_csv(
        summary,
        config.REPORTS_DIR / "split_summary.csv"
    )

    # ---------------------------------------------------------
    # 6. Explicit coverage report for all markets
    # ---------------------------------------------------------

    coverage_rows = []

    for market in markets:

        market_features = f[f["market"] == market]
        market_labelled = lab[lab["market"] == market]

        total_feature_rows = len(market_features)
        valid_targets = len(market_labelled)

        details = market_split_details.get(market, {})

        coverage_rows.append({
            "market": market,
            "feature_rows": int(total_feature_rows),
            "valid_target_rows": int(valid_targets),
            "missing_or_invalid_targets": int(
                total_feature_rows - valid_targets
            ),
            "train_rows": int(
                details.get("train_observations", 0)
            ),
            "validation_rows": int(
                details.get("validation_observations", 0)
            ),
            "test_rows": int(
                split_counts.loc[market, "test"]
            ),
            "status": (
                "no_valid_targets"
                if valid_targets == 0
                else details.get("status", "unknown")
            )
        })

    coverage = pd.DataFrame(coverage_rows)

    save_csv(
        coverage,
        config.REPORTS_DIR / "split_market_coverage.csv"
    )

    # ---------------------------------------------------------
    # 7. Split metadata
    # ---------------------------------------------------------

    info = {
        "last_train_date": str(last_train_date.date()),
        "test_start": str(test_start_date.date()),
        "test_end": str(test_end_date.date()),
        "validation_method": (
            "market-specific latest observed pre-test target rows"
        ),
        "validation_fraction": float(config.VAL_FRAC),
        "minimum_validation_rows": 5,
        "minimum_training_rows": 20,
        "test_fraction": float(config.TEST_FRAC),
        "total_markets": int(len(markets)),
        "markets": markets,
        "labelled_rows": int(len(lab)),
        "unlabelled_or_invalid_target_rows": int(
            len(f) - len(lab)
        ),
        "rows_by_split": {
            str(k): int(v)
            for k, v in lab["split"].value_counts().items()
        },
        "market_split_details": market_split_details,
        "test_days": int(len(cal) - split_idx)
    }

    write_json(
        info,
        config.PROCESSED_DIR / "split_info.json"
    )

    # ---------------------------------------------------------
    # 8. Final checks and output
    # ---------------------------------------------------------

    if set(coverage["market"]) != set(markets):
        raise AssertionError(
            "Market coverage report does not contain every market."
        )

    if not lab["target"].map(np.isfinite).all():
        raise AssertionError(
            "Non-finite target entered the model dataset."
        )

    print("\nSTAGE 8 - CHRONOLOGICAL SPLIT")

    print(f"Markets represented: {len(markets)}")
    print(f"Feature rows: {len(f)}")
    print(f"Valid target rows: {len(lab)}")
    print(
        f"Missing/invalid target rows: "
        f"{len(f) - len(lab)}"
    )

    print("\nGlobal split:")
    print(f"Last pre-test target date: {last_train_date.date()}")
    print(f"Test starts: {test_start_date.date()}")
    print(f"Test ends: {test_end_date.date()}")

    print("\nObserved target rows by market and split:")
    print(summary.to_string(index=False))

    print("\nMarket coverage:")
    print(coverage.to_string(index=False))

    print("\nStage 8 completed successfully.")


if __name__ == "__main__":
    main()
