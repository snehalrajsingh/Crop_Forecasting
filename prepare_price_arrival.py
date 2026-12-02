import pandas as pd
from pathlib import Path
import re

# -------------------------------------------------
# 1. File paths
# -------------------------------------------------

raw_folder = Path("data/raw")

price_file = raw_folder / "odisha_brinjal_prices_excluding_athagarh.csv"

arrival_file = raw_folder / (
    "Brinjal_Odisha_16_Markets_Daily_Arrivals_2021-01-01_to_2026-05-31.csv"
)

output_file = raw_folder / "price_arrival_raw.csv"


# -------------------------------------------------
# 2. Market-name standardisation
# -------------------------------------------------

def normalize_market(name):
    """
    Standardise market names so that:
    Angul APMC -> Angul
    Bargarh(Barapalli) APMC -> Bargarh(Barapalli)
    """

    name = str(name).strip()

    # Remove APMC only if it appears at the end
    name = re.sub(r"\s+APMC$", "", name, flags=re.IGNORECASE)

    # Remove extra spaces
    name = re.sub(r"\s+", " ", name)

    return name.strip()


# -------------------------------------------------
# 3. Read actual price dataset
# -------------------------------------------------

print("Reading real price dataset...")

price = pd.read_csv(price_file)

price["market"] = price["Market"].apply(normalize_market)

price["date"] = pd.to_datetime(
    price["Arrival_Date"],
    errors="coerce"
).dt.normalize()

for column in ["Min_Price", "Max_Price", "Modal_Price"]:
    price[column] = pd.to_numeric(
        price[column],
        errors="coerce"
    )

# Remove rows with invalid market/date
price = price.dropna(subset=["market", "date"])

print("Original price rows:", len(price))
print("Price markets:", price["market"].nunique())


# -------------------------------------------------
# 4. Aggregate multiple price varieties per market-day
# -------------------------------------------------

# A market may have multiple varieties or grades on
# the same date. We average the real price observations
# to create one daily market-level record.

duplicate_price_groups = price.duplicated(
    ["market", "date"],
    keep=False
).sum()

print(
    "Price rows involved in duplicate market-date groups:",
    duplicate_price_groups
)

price_daily = (
    price.groupby(["market", "date"], as_index=False)
    .agg(
        min_price=("Min_Price", "mean"),
        max_price=("Max_Price", "mean"),
        modal_price=("Modal_Price", "mean")
    )
)

print("Daily aggregated price rows:", len(price_daily))


# -------------------------------------------------
# 5. Read actual arrivals dataset
# -------------------------------------------------

print("\nReading real arrivals dataset...")

arrival = pd.read_csv(
    arrival_file,
    encoding="utf-8-sig"
)

# Keep brinjal records
arrival = arrival[
    arrival["Commodity"].astype(str).str.strip().str.lower()
    == "brinjal"
].copy()

arrival["market"] = arrival["Market"].apply(normalize_market)

# Arrival dates are in DD-MM-YYYY format
arrival["date"] = pd.to_datetime(
    arrival["Arrival Date"],
    format="%d-%m-%Y",
    errors="coerce"
).dt.normalize()

arrival["arrival_tonnes"] = pd.to_numeric(
    arrival["Arrival Quantity"],
    errors="coerce"
)

# Remove invalid market/date rows
arrival = arrival.dropna(subset=["market", "date"])

print("Original brinjal arrival rows:", len(arrival))
print("Arrival markets:", arrival["market"].nunique())


# -------------------------------------------------
# 6. Aggregate arrivals by market and date
# -------------------------------------------------

duplicate_arrival_groups = arrival.duplicated(
    ["market", "date"],
    keep=False
).sum()

print(
    "Arrival rows involved in duplicate market-date groups:",
    duplicate_arrival_groups
)

# If multiple arrival entries exist for a market-day,
# combine their quantities. The price data has already
# been aggregated, so arrival will not be multiplied
# by the number of price varieties.

arrival_daily = (
    arrival.groupby(["market", "date"], as_index=False)
    .agg(
        arrival_tonnes=("arrival_tonnes", lambda x: x.sum(min_count=1))
    )
)

print("Daily aggregated arrival rows:", len(arrival_daily))


# -------------------------------------------------
# 7. Check market-name matching
# -------------------------------------------------

price_markets = set(price_daily["market"].unique())
arrival_markets = set(arrival_daily["market"].unique())

price_markets_without_arrivals = sorted(
    price_markets - arrival_markets
)

arrival_markets_without_prices = sorted(
    arrival_markets - price_markets
)

print("\nMarkets in price data without arrivals:")
print(price_markets_without_arrivals)

print("\nMarkets in arrivals data without prices:")
print(arrival_markets_without_prices)


# -------------------------------------------------
# 8. Merge by market AND date
# -------------------------------------------------

# Keep all price dates. Arrival may be missing on some
# dates, so we use a left join and do not invent values.

combined = price_daily.merge(
    arrival_daily,
    on=["market", "date"],
    how="left",
    validate="one_to_one"
)

combined = combined[
    [
        "market",
        "date",
        "min_price",
        "max_price",
        "modal_price",
        "arrival_tonnes"
    ]
]

combined = combined.sort_values(
    ["market", "date"]
).reset_index(drop=True)


# -------------------------------------------------
# 9. Save the standardised real dataset
# -------------------------------------------------

combined.to_csv(output_file, index=False)

print("\n====================================")
print("PRICE + ARRIVAL PREPARATION COMPLETE")
print("====================================")

print("Output file:", output_file)
print("Combined rows:", len(combined))
print("Markets:", combined["market"].nunique())
print("Missing arrival values:", combined["arrival_tonnes"].isna().sum())

print("\nDate range:")
print(combined["date"].min(), "to", combined["date"].max())

print("\nFinal columns:")
print(combined.columns.tolist())

print("\nFirst 5 rows:")
print(combined.head())

print("\nSaved successfully.")
