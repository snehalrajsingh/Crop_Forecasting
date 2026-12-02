import pandas as pd
from pathlib import Path

raw_folder = Path("data/raw")

price_file = raw_folder / "odisha_brinjal_prices_excluding_athagarh.csv"
arrival_file = raw_folder / "Brinjal_Odisha_16_Markets_Daily_Arrivals_2021-01-01_to_2026-05-31.csv"

# Read the real price dataset
price_df = pd.read_csv(price_file)

print("\n========== PRICE DATA ==========")
print("Shape:", price_df.shape)
print("\nColumns:")
print(price_df.columns.tolist())

print("\nFirst 5 rows:")
print(price_df.head())

print("\nMarket names:")
print(sorted(price_df["Market"].dropna().unique()))

# Read the real arrivals dataset
arrival_df = pd.read_csv(arrival_file, encoding="utf-8-sig")

print("\n========== ARRIVAL DATA ==========")
print("Shape:", arrival_df.shape)
print("\nColumns:")
print(arrival_df.columns.tolist())

print("\nFirst 5 rows:")
print(arrival_df.head())

print("\nMarket names:")
print(sorted(arrival_df["Market"].dropna().unique()))