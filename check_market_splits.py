import pandas as pd
import config

ds = pd.read_csv(
    config.PROCESSED_DIR / "model_dataset.csv"
)

print("\nOBSERVED TARGET ROWS BY MARKET AND SPLIT\n")

counts = (
    ds[ds["target"].notna()]
    .groupby(["market", "split"])
    .size()
    .unstack(fill_value=0)
)

counts["total"] = counts.sum(axis=1)

print(counts.to_string())

print("\nMARKETS THAT FAIL THE CURRENT STAGE 9 RULE\n")

for market, row in counts.iterrows():
    train_n = row.get("train", 0)
    val_n = row.get("val", 0)
    test_n = row.get("test", 0)

    if train_n < 100 or val_n < 10 or test_n == 0:
        print(
            f"{market}: train={train_n}, "
            f"val={val_n}, test={test_n}, "
            f"total={row['total']}"
        )