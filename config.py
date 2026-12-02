"""Central settings. Change experiment rules HERE (Step 0 of the plan) so every team member uses the same ones."""
from pathlib import Path

ROOT = Path(__file__).parent

# ---- feature windows (the base paper used 5 price lags) ----
PRICE_LAGS = 5          # p_t, p_{t-1}, ... p_{t-4}
WEATHER_LAGS = 3        # weather at t, t-1, t-2  (NEVER weather at t+1: that would leak the future)
NEIGHBOUR_LAGS = 2      # neighbour price at t, t-1
N_NEIGHBOURS = 2        # nearest K markets per market

# ---- splits (chronological only; never shuffle time series) ----
TEST_FRAC = 0.10        # last 10% of dates = test (same ratio as the base paper)
VAL_FRAC = 0.20         # last 20% of the TRAIN period = validation (tuning + stacking meta-learner)

# ---- data cleaning ----
MAX_IMPUTE_GAP_DAYS = 14    # maximum past-only forward fill for price predictor lags; target prices are never imputed
MAX_MISSING_FRAC = 1.00    # markets with more than this fraction of missing days are dropped (and reported)

# ---- modelling ----
TARGET_MODE = "level"       # "level" = predict price (paper-like); "delta" = predict change vs today, then add back
SEED = 42
RF_ESTIMATORS = 200
RF_GRID = [{"max_features": mf, "min_samples_leaf": leaf} for mf in (0.33, 0.6, 1.0) for leaf in (1, 3)]
GRNN_BW_GRID = [0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.2]   # multiplied by sqrt(n_features) -> kernel width
ARIMA_GRID = {"p": range(0, 4), "d": (0, 1), "q": range(0, 3)}   # chosen by AIC, as in the paper


# =====================================================================================================
# Pipeline paths, study window and raw-file layout (added when the pipeline was split into numbered stages)
# =====================================================================================================
import os

# All data lives under DATA_ROOT. Real data -> ./data ; the synthetic smoke test uses ./data_synthetic (via run_all.py --root).
DATA_ROOT = Path(os.environ.get("AGRI_DATA_ROOT", ROOT / "data"))
RAW_DIR, INTERIM_DIR, PROCESSED_DIR = DATA_ROOT / "raw", DATA_ROOT / "interim", DATA_ROOT / "processed"
REPORTS_DIR, RESULTS_DIR, MODELS_DIR = DATA_ROOT / "reports", DATA_ROOT / "results", DATA_ROOT / "models"


def ensure_dirs():
    for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, RESULTS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


# Study window of the project dataset (the base paper used Jan 2015 - May 2021; ours is different).
START_DATE = "2021-01-01"
END_DATE = "2026-05-31"

# Raw files expected in RAW_DIR. distances_raw.csv is OPTIONAL (road distances); if absent they are estimated.
RAW_FILES = {"price": "price_arrival_raw.csv", "weather": "weather_raw.csv",
             "markets": "markets_raw.csv", "distances": "distances_raw.csv"}

# standard_name -> column name in YOUR raw file. Edit the right-hand side if your export uses other headers.
# (I have not verified AGMARKNET's current export headers; adjust these after you download the data.)
PRICE_COLUMNS = {"market": "market", "date": "date", "min_price": "min_price", "max_price": "max_price",
                 "modal_price": "modal_price", "arrival": "arrival_tonnes"}
WEATHER_COLUMNS = {"station": "station", "date": "date", "rainfall_mm": "rainfall_mm",
                   "temp_max_c": "temp_max_c", "temp_min_c": "temp_min_c"}
MARKET_COLUMNS = {"market": "market", "district": "district", "state": "state",
                  "latitude": "latitude", "longitude": "longitude", "weather_station": "weather_station"}
DISTANCE_COLUMNS = {"from_market": "from_market", "to_market": "to_market", "distance_km": "distance_km"}

# ---- plausibility bounds used in cleaning (assumed limits, not official standards) ----
RAIN_MAX_MM = 1000.0
TEMP_RANGE_C = (-5.0, 55.0)
STUDY_BBOX = {"lat": (17.5, 22.7), "lon": (81.3, 87.6)}     # approx. Odisha; coordinates outside only trigger a WARNING
MAX_MISSING_FRAC_WEATHER = 0.30
OUTLIER_MAD_MULT = 6.0                                       # price flagged (NOT changed) if > 6 robust-sigmas from rolling median
REQUIRE_WEATHER = True                                       # drop markets that have no weather after the merge

# ---- transport assumptions (PLACEHOLDERS: replace with a real, cited transport rate and real road distances) ----
ROAD_CIRCUITY = 1.3                  # road distance ~ straight-line distance x this factor
COST_PER_KM_PER_QUINTAL = 0.5        # Rs per km per quintal  <-- PLACEHOLDER, not a measured value

# ---- quick mode for smoke tests (fewer trees / smaller grids) ----
if os.environ.get("AGRI_QUICK") == "1":
    RF_ESTIMATORS, RF_GRID = 40, RF_GRID[:2]
    GRNN_BW_GRID = GRNN_BW_GRID[1:5]
