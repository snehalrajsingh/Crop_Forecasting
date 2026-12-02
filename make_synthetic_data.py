"""Generate SYNTHETIC RAW datasets (the three raw files) to smoke-test the pipeline: python make_synthetic_data.py
Writes to ./data_synthetic/raw/ . These are NOT real prices/weather/locations; nothing learned from them applies to real markets.

Planted structure (so we can check the ablations CAN detect real signal):
  * yearly seasonality + AR(1) noise
  * a regional shock reaching market j with a j-day delay -> neighbour prices carry information
  * rainfall two days earlier raises price -> weather carries information
Deliberate raw-data defects (to exercise preprocessing): ~3% missing days, duplicate rows, zero/negative prices,
rows outside the study window, a text price, a weather gap, an out-of-range temperature, a market with too much missing data.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import config

rng = np.random.default_rng(7)
raw = Path(__file__).parent / "data_synthetic" / "raw"
raw.mkdir(parents=True, exist_ok=True)

days = pd.date_range(config.START_DATE, config.END_DATE, freq="D")      # 2021-01-01 .. 2026-05-31
n, doy = len(days), days.dayofyear.values
markets = ["M0", "M1", "M2", "M3", "M4", "M5", "SPARSE"]
stations = {"M0": "S0", "M1": "S1", "M2": "S2", "M3": "S3", "M4": "S4", "M5": "S4", "SPARSE": "S6"}   # M4 and M5 share a station

regional = np.zeros(n)
for t in range(1, n):
    regional[t] = 0.97 * regional[t - 1] + rng.normal(0, 60)

price_rows, wx = [], {}
for j, m in enumerate(markets):
    st = stations[m]
    if st not in wx:
        rain = rng.exponential(3, n) * (1 + 1.5 * np.sin(2 * np.pi * (doy - 150) / 365) ** 2) * (rng.random(n) < 0.45)
        tmax = 32 + 6 * np.sin(2 * np.pi * (doy - 100) / 365) + rng.normal(0, 1.5, n)
        wx[st] = pd.DataFrame({"station": st, "date": days, "rainfall_mm": rain.round(1), "temp_max_c": tmax.round(1),
                               "temp_min_c": (tmax - rng.uniform(6, 10, n)).round(1)})
    rain = wx[st]["rainfall_mm"].values
    idio = np.zeros(n)
    for t in range(1, n):
        idio[t] = 0.8 * idio[t - 1] + rng.normal(0, 40)
    modal = np.maximum(1800 + 150 * j + 350 * np.sin(2 * np.pi * (doy - 120) / 365) + np.roll(regional, j) + idio + 12 * np.roll(rain, 2), 300).round(0)
    df = pd.DataFrame({"market": m, "date": days, "min_price": (modal * 0.9).round(0), "max_price": (modal * 1.1).round(0),
                       "modal_price": modal, "arrival_tonnes": rng.uniform(1, 20, n).round(1)})
    df = df[rng.random(n) > (0.45 if m == "SPARSE" else 0.03)]
    price_rows.append(df)
price = pd.concat(price_rows, ignore_index=True)

# --- inject raw-data defects ---
price = pd.concat([price, price.sample(40, random_state=1)])                                  # duplicates
price.loc[price.sample(15, random_state=2).index, "modal_price"] = 0                           # zero prices
price.loc[price.sample(10, random_state=3).index, "modal_price"] = -50                         # negative prices
price["modal_price"] = price["modal_price"].astype(object)
price.loc[price.sample(5, random_state=4).index, "modal_price"] = "NR"                         # text instead of a number
price = pd.concat([price, pd.DataFrame({"market": "M0", "date": pd.to_datetime(["2020-06-01", "2026-09-01"]), "min_price": 1, "max_price": 2,
                                        "modal_price": 1500, "arrival_tonnes": 5})])            # outside the study window
price["market"] = price["market"].where(price["market"] != "M1", "  M1 ")                       # messy name
price.sample(frac=1, random_state=5).to_csv(raw / "price_arrival_raw.csv", index=False)

wxall = pd.concat(wx.values(), ignore_index=True)
wxall = wxall[~((wxall["station"] == "S2") & wxall["date"].between("2023-03-01", "2023-03-20"))]   # a 20-day weather gap
wxall = wxall[np.random.default_rng(9).random(len(wxall)) > 0.02]
wxall.loc[wxall.sample(5, random_state=6).index, "temp_max_c"] = 99                            # impossible temperature
wxall.to_csv(raw / "weather_raw.csv", index=False)

pos = {m: (rng.uniform(19.0, 21.5), rng.uniform(83.0, 86.5)) for m in markets}                  # synthetic coordinates inside Odisha's box
pd.DataFrame([{"market": m, "district": f"District_{m}", "state": "Odisha", "latitude": round(pos[m][0], 4),
               "longitude": round(pos[m][1], 4), "weather_station": stations[m]} for m in markets]).to_csv(raw / "markets_raw.csv", index=False)
print("wrote synthetic raw files to", raw)
