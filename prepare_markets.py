
import pandas as pd
from pathlib import Path
from io import StringIO

source = Path("data/raw/weather_dataset_jan-2021-may-2026.csv.xls")
lines = source.read_text(encoding="utf-8-sig").splitlines()

# Find the daily weather table header
weather_header = next(
    i for i, line in enumerate(lines)
    if line.startswith("location_id,time,")
)

# Read the location metadata table
separator = next(
    i for i, line in enumerate(lines)
    if line.strip() == ""
)

locations = pd.read_csv(
    StringIO("\n".join(lines[:separator]))
)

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

locations["market"] = locations["location_id"].map(market_names)

# The weather station name must match weather_raw.csv
locations["weather_station"] = locations["market"]

# Districts: use the districts assigned to your project markets
districts = {
    "Angul": "Angul",
    "Athagarh": "Cuttack",
    "Bahadajholla": "Nayagarh",
    "Balugaon": "Khordha",
    "Banki": "Cuttack",
    "Bargarh": "Bargarh",
    "Bargarh(Barapalli)": "Bargarh",
    "Betnoti": "Mayurbhanj",
    "Champua": "Keonjhar",
    "Dhenkanal": "Dhenkanal",
    "Hinjilicut": "Ganjam",
    "Jaleswar": "Balasore",
    "Khunthabandha": "Boudh",
    "Nimapara": "Puri",
    "Sarankul": "Nayagarh",
    "Khariar": "Nuapada",
    "Boudh": "Boudh",
}

locations["district"] = locations["market"].map(districts)
locations["state"] = "Odisha"

markets_raw = locations[
    ["market", "district", "state", "latitude", "longitude", "weather_station"]
]

output = Path("data/raw/markets_raw.csv")
markets_raw.to_csv(output, index=False)

print("Markets file created!")
print("Rows:", len(markets_raw))
print(markets_raw.to_string(index=False))
print("Saved to:", output)
