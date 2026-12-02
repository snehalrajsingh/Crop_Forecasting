# AI/ML pipeline fixes

## Applied

1. **Target leakage from price imputation removed.** Missing modal-price targets remain null. Evaluation rows require an actually observed next-day target. Predictor price lags use past-only forward fill, limited to `MAX_IMPUTE_GAP_DAYS`; no backward fill or two-sided interpolation is used.
2. **Weather preprocessing made causal.** Rainfall and temperature use past-only forward fill for at most seven days. Leading/long gaps remain null; full-period month medians, centered interpolation, and backward fill were removed.
3. **Market retention no longer depends on every daily weather value being present.** A market is dropped for missing weather only when it has no matched weather observations at all. Missing daily values remain visible and affected feature rows are excluded.
4. **Master validation updated.** It validates observed prices/weather values, allows missing daily targets/weather, and reports per-market missingness.
5. **EDA corrected.** Summary statistics now use observed prices only and report missing target-day percentage instead of calling missing targets “imputed”.
6. **MAPE made safe.** Zero/near-zero actual values are excluded from MAPE, and `n_mape` is reported; other metrics use all finite paired rows.
7. **Diebold–Mariano test improved.** Uses a Bartlett/Newey–West HAC estimate with automatic lag selection and the small-sample correction. The test remains a one-sided test for lower squared-error loss by the first model.
8. **Recommendation backtest labelled correctly.** Outputs explicitly state that transport-cost assumptions are placeholders and results are illustrative, not validated profit estimates.
9. **Documentation and tests updated** to describe the new data-handling and evaluation rules.

## Deliberately not changed

- `START_DATE` and `END_DATE` in `config.py` are unchanged.
- Real raw datasets were not added, extracted, renamed, or mapped. The `data/raw/` directory remains an empty input location with `.gitkeep`.
- No claims about real-data model accuracy, market coverage, weather mapping, or recommendation profitability are made.

## Verification performed

- Python compilation: passed.
- `tests/test_pipeline.py`: passed.
- `tests/test_preprocessing.py`: passed.
- Synthetic quick smoke run: stages 1–8 passed. Stage 9 model training was not completed within the available execution window.
