
import pandas as pd
from pathlib import Path
from io import StringIO

source = Path("data/raw/weather_dataset_jan-2021-may-2026.csv.xls")

lines = source.read_text(encoding="utf-8-sig").splitlines()

# Locate the second table header
weather_header = next(
    i for i, line in enumerate(lines)
    if line.startswith("location_id,time,")
)

# Read location metadata
separator = next(
    i for i, line in enumerate(lines)
    if line.strip() == ""
)

locations = pd.read_csv(
    StringIO("\n".join(lines[:separator]))
)

# Read daily weather observations
weather = pd.read_csv(
    source,
    skiprows=weather_header
)

# Map location IDs to the markets in your dataset
market_names = {
    0: "Angul",
    1: "Athagarh",
    2: "Bahadajholla",
    3: "Balugaon",
    4: "Banki",
    5: "Bargarh",
    6: "Bargarh(Barapalli)",
    7: "Betnoti",
    8: "Champua",
    9: "Dhenkanal",
    10: "Hinjilicut",
    11: "Jaleswar",
    12: "Khunthabandha",
    13: "Nimapara",
    14: "Sarankul",
    15: "Khariar",
    16: "Boudh",
}

# Map location ID to market name
weather["market"] = weather["location_id"].map(market_names)

# Convert to the column names required by Stage 2
weather_raw = weather.rename(columns={
    "time": "date",
    "precipitation_sum (mm)": "rainfall_mm",
    "temperature_2m_max (°C)": "temp_max_c",
    "temperature_2m_min (°C)": "temp_min_c",
})

weather_raw = weather_raw[
    ["market", "date", "rainfall_mm", "temp_max_c", "temp_min_c"]
]

weather_raw = weather_raw.rename(columns={"market": "station"})

# Save converted weather data
output = Path("data/raw/weather_raw.csv")
weather_raw.to_csv(output, index=False)

print("Weather conversion complete!")
print("Rows:", len(weather_raw))
print("Markets:", weather_raw["station"].nunique())
print("Saved to:", output)
print(weather_raw.head())
