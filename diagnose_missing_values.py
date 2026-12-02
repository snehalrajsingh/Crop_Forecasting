import pandas as pd
import config
from features import FEATURE_SETS, columns_for

ds = pd.read_csv(
    config.PROCESSED_DIR / "model_dataset.csv"
)

# Keep rows with real target prices for this diagnostic
ds = ds[ds["target"].notna()].copy()

for market in sorted(ds["market"].unique()):
    d = ds[ds["market"] == market]

    print("\n" + "=" * 70)
    print("MARKET:", market)

    for fs, groups in FEATURE_SETS.items():
        cols = [
            c for c in columns_for(groups, d.columns)
            if c in d.columns and d[c].notna().any()
        ]

        if not cols:
            continue

        # Rows that would remain with the current dropna logic
        complete_rows = d.dropna(subset=cols)

        print(
            f"\n{fs}: "
            f"target rows={len(d)}, "
            f"complete rows={len(complete_rows)}, "
            f"lost={len(d) - len(complete_rows)}"
        )

        # Which individual columns have the most missing values?
        missing = d[cols].isna().sum()
        missing = missing[missing > 0].sort_values(
            ascending=False
        )

        if not missing.empty:
            print("Most missing features:")
            print(missing.head(10).to_string())