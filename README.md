# ML pipeline – AgriPrice Advisor
Theme: AI/ML in Agriculture (Agri-Tech) – brinjal price forecasting and farmer market-decision support.
Team: Snehal Raj Singh (BT24GCS075), Smera Makkar (BT24GCS047), Navrang Choudhary (BT24GCS049)
Base paper: Paul et al. (2022), PLOS ONE 17(7): e0270553. Study window: **1 Jan 2021 – 31 May 2026**.

## Read first
* **No real data is included.** `data_synthetic/` is machine-generated to test the code. Its results say nothing about real markets, and
  no claim that weather, neighbours or stacking help can be made until the pipeline runs on real data.
* **ARIMA is written but was never run** (statsmodels was not installed where this was built). Stage 9 skips it with a warning if
  it is missing; install `requirements.txt` and check those rows yourself.
* Verification after the leakage-safety revision: `python -m compileall -q .`, `python tests/test_pipeline.py`, and
  `python tests/test_preprocessing.py` pass. The synthetic quick smoke run passed stages 1–8; model training (stage 9)
  was not completed in the available execution window. No real-data training or forecast-service validation is claimed.

## The three datasets (put real files in `data/raw/`)
| File | Required columns (rename in `config.py` if your headers differ) |
|---|---|
| price_arrival_raw.csv | market, date, modal_price (+ min_price, max_price, arrival_tonnes) |
| weather_raw.csv | station, date, rainfall_mm (+ temp_max_c, temp_min_c) |
| markets_raw.csv | market, latitude, longitude, weather_station (+ district, state) |
| distances_raw.csv (optional) | from_market, to_market, distance_km |

AGMARKNET's current export headers have not been verified, so check the mapping after you download. See `DATA_SOURCES.md`.

## Stages (`python run_all.py`; synthetic smoke test: `python make_synthetic_data.py && python run_all.py --root data_synthetic --quick`)
| # | Script | Does | Main output | Feeds slide |
|---|---|---|---|---|
| 1 | 01_preprocess_price_arrival.py | window filter, invalid values, duplicates, daily calendar, outlier flags, preserve missing targets, drop sparse markets | interim/price_arrival_clean.csv, reports/price_quality_report.csv | Methodology |
| 2 | 02_preprocess_weather.py | range checks, tmax<tmin, past-only weather forward fill, flags | interim/weather_clean.csv | Methodology |
| 3 | 03_preprocess_market_geo.py | coordinates check, distances (provided or haversine x circuity), transport cost, nearest neighbours | interim/market_neighbours.csv | Methodology |
| 4 | 04_merge_master_dataset.py | joins the three into the master daily dataset | processed/master_dataset.csv, reports/merge_report.json | Methodology / Experimental setup |
| 5 | 05_validate_master.py | hard quality gate (stops the run on failure) | reports/master_validation.json | Methodology |
| 6 | 06_eda.py | Table-1-style statistics, seasonality, weather-lag and inter-market correlations | reports/eda/*.png, summary_stats.csv | Workflow (EDA) |
| 7 | 07_feature_engineering.py | lags, calendar, lagged weather, neighbour lags; dictionary; correlations | processed/features_all.csv, reports/feature_dictionary.csv | Methodology |
| 8 | 08_split_data.py | chronological train / val / test (90/10, then 80/20 of train) | processed/model_dataset.csv, split_info.json | Experimental setup |
| 9 | 09_train_models.py | Naive, ARIMA*, GRNN, RF, Stack on feature sets A–E; tuning on validation only; feature importance | results/predictions_test.csv, tuning.json, final_choice.json | Experimental setup |
| 10 | 10_evaluate_models.py | ME/MAE/RMSE/MAPE, comparison table, bar graph, actual-vs-predicted, scatter, residuals | results/model_comparison.csv, results/figures/ | Results & Discussion |
| 11 | 11_ablation_experiments.py | weather / neighbour / stacking ablations + Diebold-Mariano | results/ablation_summary.csv, dm_tests.csv | Results & Discussion |
| 12 | 12_recommender_backtest.py | would following the recommendation have beaten selling at home? | results/backtest_summary.csv | Results & Discussion |
| 13 | 13_export_final_model.py | refit chosen stack on all rows, save per-market bundles | models/stack_<market>.joblib | Deployment / Prediction |

`serve_forecast.py --panel <root>/processed/master_dataset.csv --models-dir <root>/models` serves next-day forecasts.
Shared code: `config.py` (all settings), `common.py`, `features.py`, `models.py`, `evaluate.py`.

## Mapping to the final-evaluation slide template
Problem statement / Objectives -> project proposal. Workflow diagram -> the stage table above (draw it from your real steps).
Experimental setup -> fill in your hardware/OS/Python version; dataset size = rows in master_dataset.csv, features = feature_dictionary.csv,
target = next-day modal price, split = split_info.json, hyper-parameters = config.py + tuning.json. Results -> model_comparison.csv and
results/figures. Discussion -> ablation_summary.csv, dm_tests.csv, feature_importance.csv. References -> DATA_SOURCES.md.

## Design choices (and why)
* Chronological split with one global split date, so every market is scored on the same days (needed by the recommender back-test).
* One-step-ahead forecasts: the recommender needs tomorrow's price. The base paper's exact multi-step protocol is not fully specified in
  the text available, so no claim of replicating it is made.
* No leakage: weather and neighbour features use day t and earlier only; calendar features describe the target day.
* Ablations change one feature group at a time (A lags only = paper-like, B +calendar, C +weather, D +neighbours, E all).
* Stacking meta-learner trained on out-of-sample predictions (non-negative linear regression over GRNN and RF). Hyper-parameters and meta-weights use the validation block; interpret validation selection accordingly.
* Diebold-Mariano comparisons use a Newey-West/Bartlett HAC variance estimate with an automatic lag choice and small-sample correction. Statistical results remain conditional on the forecast sample and should be reported with effect sizes, not p-values alone.
* MAPE excludes zero/near-zero actual prices and reports the number of rows used for MAPE (`n_mape`); MAE/RMSE use all finite paired observations.
* Recommender back-test transport costs remain placeholders until supported by real road distances and a cited transport rate. Its output is explicitly labelled illustrative and is not validated profit evidence.
* Final feature set chosen by validation error of the better base model, never test error.
* Missing data (leakage-safe): target modal prices are NEVER imputed and missing target dates are excluded from supervised scoring. Price predictor lags use past-only forward fill for at most 14 days; neighbour price lags use the same rule. Weather variables use past-only forward fill for at most 7 days; leading and longer gaps remain missing and affected feature rows are excluded. No centered interpolation, backward fill, or full-period monthly statistic is used. Imputation/missingness flags and coverage reports must be reviewed before interpreting results.
* Transport cost and road circuity are PLACEHOLDERS (config.py); the back-test is only as valid as they are.
* Not implemented: the Model Confidence Set test used by the base paper (only Diebold-Mariano is provided).

## Suggested split of work (3 people)
| Member | Stages |
|---|---|
| Snehal Raj Singh | 1–5: collect the three datasets, preprocessing, merge, validation, DATA_SOURCES.md |
| Smera Makkar | 6–9: EDA, feature engineering, split, model training and tuning |
| Navrang Choudhary | 10–13: evaluation, ablations, back-test, export/serving, results write-up |
(Only a suggestion; evaluation is individual, so make sure each person can explain every stage.)
