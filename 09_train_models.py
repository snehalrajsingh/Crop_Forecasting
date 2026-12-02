"""
STAGE 9 - Train GRNN, Random Forest, chronological stacking and ARIMA.

Key safeguards:
- All registered markets remain in the eligibility and coverage reports.
- Missing/non-finite targets are never imputed or used as labels.
- GRNN and Random Forest eligibility is independent of stacking eligibility.
- Validation metrics are all calculated in original price-level units.
- Stacking is trained only when the chronological training block is large enough.
- Feature-set selection uses a common stacking-eligible market population and
  normalises each market's stack error by its own naive validation RMSE.
- ARIMA availability is tested by importing the actual ARIMA class, not merely
  checking whether the statsmodels package is installed.
"""

import argparse
import json
import warnings

import numpy as np
import pandas as pd

import config
from common import save_csv, write_json
from features import FEATURE_SETS, columns_for
from models import (
    GRNN,
    StackedGRNNRF,
    arima_one_step,
    make_rf,
    tune_grnn,
    tune_rf,
)

# GRNN/RF can be attempted with fewer observations than stacking.
MIN_BASE_TRAIN_ROWS = 10
MIN_STACK_TRAIN_ROWS = 13
MIN_VALIDATION_ROWS = 5
MIN_TEST_ROWS = 1
MIN_FEATURE_SELECTION_MARKET_COVERAGE = 0.80
FALLBACK_FEATURE_SET = "C_calendar_weather"


def offset(df):
    """Convert delta predictions to/from price levels when configured."""
    if config.TARGET_MODE == "level":
        return np.zeros(len(df), dtype=float)
    if config.TARGET_MODE != "delta":
        raise ValueError(f"Unsupported TARGET_MODE: {config.TARGET_MODE}")
    if "price_lag0" not in df.columns:
        raise ValueError("Delta forecasting requires price_lag0.")
    values = pd.to_numeric(
        df["price_lag0"], errors="coerce"
    ).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Delta mode received non-finite price_lag0.")
    return values


def finite_rows(df, columns):
    """Return a Boolean Series for rows finite across all requested columns."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if not columns:
        return pd.Series(False, index=df.index)
    values = df[columns].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)
    return pd.Series(np.isfinite(values).all(axis=1), index=df.index)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if (
        len(y_true) == 0
        or len(y_true) != len(y_pred)
        or not np.isfinite(y_true).all()
        or not np.isfinite(y_pred).all()
    ):
        return np.nan
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def load_inputs():
    ds = pd.read_csv(
        config.PROCESSED_DIR / "model_dataset.csv",
        parse_dates=["date", "target_date"],
    )
    with open(
        config.PROCESSED_DIR / "split_info.json", encoding="utf-8"
    ) as f:
        info = json.load(f)

    required = {"market", "date", "target_date", "target", "split"}
    missing = sorted(required - set(ds.columns))
    if missing:
        raise ValueError(f"model_dataset.csv missing columns: {missing}")
    if ds.empty:
        raise RuntimeError("model_dataset.csv is empty.")
    if ds.duplicated(["market", "target_date"]).any():
        raise ValueError(
            "Duplicate market-target_date rows in model_dataset.csv."
        )
    if not set(ds["split"].dropna().unique()).issubset(
        {"train", "val", "test"}
    ):
        raise ValueError("Unexpected split label in model_dataset.csv.")

    markets = sorted(
        set(info.get("markets") or ds["market"].dropna().unique())
    )
    if not markets:
        raise RuntimeError("No markets found in Stage 8 split information.")

    unexpected = sorted(set(ds["market"].dropna()) - set(markets))
    if unexpected:
        raise ValueError(f"Dataset contains unregistered markets: {unexpected}")

    # Preserve the registered market list even when a market has no valid
    # target observations. Only invalid target rows are excluded from modelling.
    ds["target"] = pd.to_numeric(ds["target"], errors="coerce")
    finite_target = ds["target"].notna() & np.isfinite(
        ds["target"].to_numpy(dtype=float)
    )
    invalid_target_counts = (
        ds.loc[~finite_target].groupby("market").size().to_dict()
    )
    ds = ds.loc[finite_target].copy()

    if ds.empty:
        raise RuntimeError("No finite target observations in model_dataset.csv.")

    last_train_date = pd.Timestamp(info["last_train_date"])
    return ds, info, markets, last_train_date, invalid_target_counts


def actual_arima_import():
    """
    Test the exact import required by arima_one_step.
    Importing the top-level statsmodels package is not sufficient.
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA  # noqa: F401
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def arima_predictions(market, master, last_train_date, test_dates):
    """Generate fixed-parameter sequential one-step ARIMA test predictions."""
    price = (
        master.loc[master["market"] == market]
        .set_index("date")["price"]
        .sort_index()
    )
    price = pd.to_numeric(
        price, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    if price.index.has_duplicates:
        raise ValueError(f"Duplicate ARIMA dates for {market}.")

    # ARIMA must use finite observed historical prices only.
    price = price.dropna()
    test_dates = pd.DatetimeIndex(
        pd.to_datetime(test_dates)
    ).dropna().unique().sort_values()

    if len(test_dates) == 0:
        return pd.DataFrame(), None, 0

    pred, order = arima_one_step(price, last_train_date)
    pred = pred.reindex(test_dates)
    actual = price.reindex(test_dates)

    valid = (
        pred.notna()
        & actual.notna()
        & np.isfinite(pred.to_numpy(dtype=float))
        & np.isfinite(actual.to_numpy(dtype=float))
    )
    pred = pred.loc[valid]
    actual = actual.loc[valid]

    frame = pd.DataFrame()
    if len(pred):
        frame = pd.DataFrame({
            "market": market,
            "model": "ARIMA",
            "target_date": pred.index,
            "y_true": actual.to_numpy(dtype=float),
            "y_pred": pred.to_numpy(dtype=float),
        })
    return frame, order, len(pred)



def arima_meta_predictions(market, master, rows):
    """
    Produce causal one-step ARIMA predictions aligned to rows.target_date.

    ARIMA order and parameters are fitted only on the prefix ending immediately
    before the first chronological meta-training target. The fitted model is
    then applied sequentially; each later one-step prediction uses only
    observations preceding that target date.
    """
    from statsmodels.tsa.arima.model import ARIMA

    rows = rows.sort_values("target_date").copy()
    if rows.empty:
        raise ValueError("Cannot create ARIMA meta predictions for empty rows.")

    price = (
        master.loc[master["market"] == market]
        .set_index("date")["price"]
        .sort_index()
    )
    price = pd.to_numeric(
        price, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if price.index.has_duplicates:
        raise ValueError(f"Duplicate ARIMA dates for {market}.")

    n = len(rows)
    initial = max(
        StackedGRNNRF.MIN_INITIAL_BASE, int(np.ceil(0.40 * n))
    )
    initial = min(initial, n - StackedGRNNRF.MIN_META_ROWS)
    first_meta_row = rows.iloc[initial]
    cutoff = pd.Timestamp(first_meta_row["date"])
    fit_series = price.loc[price.index <= cutoff]
    if len(fit_series) < 10:
        raise RuntimeError(
            f"Insufficient ARIMA prefix for stacking: {len(fit_series)} rows."
        )

    best = None
    best_aic = np.inf
    best_order = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p in config.ARIMA_GRID["p"]:
            for d in config.ARIMA_GRID["d"]:
                for q in config.ARIMA_GRID["q"]:
                    try:
                        fitted = ARIMA(
                            fit_series.to_numpy(), order=(p, d, q)
                        ).fit()
                        if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                            best = fitted
                            best_aic = fitted.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue
        if best is None:
            raise RuntimeError("No ARIMA order could be fitted for stack OOF.")

        applied = best.apply(price.to_numpy())
        predicted = applied.get_prediction(
            start=len(fit_series)
        ).predicted_mean

    predicted = pd.Series(
        np.asarray(predicted, dtype=float),
        index=price.index[len(fit_series):],
    )
    aligned = predicted.reindex(pd.to_datetime(rows["target_date"]))
    result = np.full(len(rows), np.nan, dtype=float)
    # Initial observations are never used to fit the meta-learner. Give them a
    # finite placeholder solely to satisfy the model input contract.
    result[:initial] = 0.0
    result[initial:] = aligned.iloc[initial:].to_numpy(dtype=float)
    if not np.isfinite(result).all():
        missing_dates = rows.loc[
            ~np.isfinite(result), "target_date"
        ].astype(str).tolist()[:5]
        raise RuntimeError(
            "ARIMA OOF predictions missing for meta rows: "
            + ", ".join(missing_dates)
        )
    return result, list(best_order), initial

def add_prediction_frame(
    frames, market, model_name, dates, y_true, y_pred
):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) != len(y_pred) or len(y_true) != len(dates):
        raise ValueError(f"Prediction length mismatch for {market}/{model_name}.")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError(f"Non-finite predictions for {market}/{model_name}.")
    frames.append(pd.DataFrame({
        "market": market,
        "model": model_name,
        "target_date": pd.to_datetime(dates),
        "y_true": y_true,
        "y_pred": y_pred,
    }))


def main():
    parser = argparse.ArgumentParser(
        description="Train GRNN, RF, chronological stacking and ARIMA."
    )
    parser.add_argument(
        "--final-feature-set",
        choices=list(FEATURE_SETS),
        default=None,
    )
    parser.add_argument(
        "--markets",
        nargs="*",
        default=None,
        help="Optional diagnostic subset; output files are overwritten.",
    )
    parser.add_argument(
        "--require-arima",
        action="store_true",
        help="Stop before training if the Statsmodels ARIMA import is blocked.",
    )
    args = parser.parse_args()

    config.ensure_dirs()
    ds, info, all_markets, last_train_date, invalid_target_counts = load_inputs()

    if args.markets:
        unknown = sorted(set(args.markets) - set(all_markets))
        if unknown:
            raise ValueError(f"Unknown markets requested: {unknown}")
        markets = sorted(set(args.markets))
    else:
        markets = all_markets

    if not markets:
        raise RuntimeError("No markets selected.")

    arima_ok, arima_import_error = actual_arima_import()
    master = None
    if arima_ok:
        master_path = config.PROCESSED_DIR / "master_dataset.csv"
        master = pd.read_csv(master_path, parse_dates=["date"])
        missing = {"market", "date", "price"} - set(master.columns)
        if missing:
            raise ValueError(
                f"master_dataset.csv missing columns: {sorted(missing)}"
            )
    else:
        print(
            "WARNING: ARIMA is unavailable because its implementation "
            f"could not be imported: {arima_import_error}"
        )
        if args.require_arima:
            raise RuntimeError(
                "ARIMA was required but Statsmodels ARIMA cannot be imported. "
                "Resolve the Windows Application Control/DLL issue first."
            )

    prediction_frames = []
    tuning = {}
    validation_rows = []
    importance_rows = []
    eligibility_rows = []
    arima_status_rows = []

    for market in markets:
        d = ds.loc[ds["market"] == market].copy()
        print(f"\n[{market}]")

        # ARIMA is attempted independently of the feature-set models.
        test_dates_for_arima = d.loc[
            d["split"] == "test", "target_date"
        ]
        if arima_ok:
            try:
                frame, order, count = arima_predictions(
                    market, master, last_train_date, test_dates_for_arima
                )
                if not frame.empty:
                    prediction_frames.append(frame)
                status = (
                    "completed" if count
                    else "no_finite_test_predictions"
                )
                tuning[f"{market}|ARIMA"] = {
                    "status": status,
                    "order": list(order) if order is not None else None,
                    "test_predictions": int(count),
                    "protocol": "fixed_parameters_sequential_one_step",
                }
            except Exception as exc:
                status = f"failed: {type(exc).__name__}: {exc}"
                tuning[f"{market}|ARIMA"] = {"status": status}
                print(f"  ARIMA failed: {status}")
        else:
            status = f"unavailable: {arima_import_error}"
            tuning[f"{market}|ARIMA"] = {
                "status": "unavailable",
                "reason": arima_import_error,
            }
        arima_status_rows.append({"market": market, "status": status})

        # Cache one-step ARIMA predictions for validation and test. These are
        # reused by every feature-set stack for this market.
        arima_val_lookup = pd.Series(dtype=float)
        arima_test_lookup = pd.Series(dtype=float)
        if arima_ok and status == "completed":
            try:
                val_dates_for_arima = d.loc[
                    d["split"] == "val", "target_date"
                ]
                # Validation forecasts must use the end of this market's
                # training split, not the later train/test boundary.
                train_target_dates = pd.to_datetime(
                    d.loc[d["split"] == "train", "target_date"]
                ).dropna()
                if train_target_dates.empty:
                    raise RuntimeError(
                        "No training target dates available for ARIMA validation."
                    )
                validation_arima_cutoff = train_target_dates.max()
                val_frame, _, _ = arima_predictions(
                    market, master, validation_arima_cutoff, val_dates_for_arima
                )
                if not val_frame.empty:
                    arima_val_lookup = val_frame.set_index(
                        "target_date"
                    )["y_pred"]
                test_frame, _, _ = arima_predictions(
                    market, master, last_train_date, test_dates_for_arima
                )
                if not test_frame.empty:
                    arima_test_lookup = test_frame.set_index(
                        "target_date"
                    )["y_pred"]
            except Exception as exc:
                print(
                    f"  ARIMA validation/test cache failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                arima_val_lookup = pd.Series(dtype=float)
                arima_test_lookup = pd.Series(dtype=float)

        for fs, groups in FEATURE_SETS.items():
            report = {
                "market": market,
                "feature_set": fs,
                "status": "",
                "reason": "",
                "stack_status": "not_attempted",
                "stack_reason": "",
                "n_features": 0,
                "train_rows": 0,
                "validation_rows": 0,
                "test_rows": 0,
                "dropped_train_rows": 0,
                "dropped_validation_rows": 0,
                "dropped_test_rows": 0,
                "invalid_target_rows_in_market": int(
                    invalid_target_counts.get(market, 0)
                ),
            }

            cols = columns_for(groups, d.columns)
            if not cols:
                report.update(
                    status="skipped",
                    reason="no_feature_columns_available",
                )
                eligibility_rows.append(report)
                print(f"  {fs}: skipped - no feature columns")
                continue

            train_raw = d[d["split"] == "train"]
            usable = []
            for col in cols:
                values = pd.to_numeric(
                    train_raw[col], errors="coerce"
                ).to_numpy(dtype=float)
                if np.isfinite(values).any():
                    usable.append(col)

            unavailable = sorted(set(cols) - set(usable))
            if unavailable:
                report.update(
                    status="skipped",
                    reason=(
                        "features_unavailable_in_training: "
                        + ", ".join(unavailable)
                    ),
                    n_features=len(usable),
                )
                eligibility_rows.append(report)
                print(f"  {fs}: skipped - unavailable features {unavailable}")
                continue
            cols = usable

            train = d[d["split"] == "train"].copy()
            val = d[d["split"] == "val"].copy()
            test = d[d["split"] == "test"].copy()

            required = list(cols)
            if (
                config.TARGET_MODE == "delta"
                and "price_lag0" not in required
            ):
                required.append("price_lag0")

            tr = train.loc[
                finite_rows(train, required + ["target"])
            ].copy().sort_values("target_date")
            va = val.loc[
                finite_rows(val, required + ["target"])
            ].copy().sort_values("target_date")
            te = test.loc[
                finite_rows(test, required + ["target"])
            ].copy().sort_values("target_date")

            report.update({
                "n_features": len(cols),
                "train_rows": len(tr),
                "validation_rows": len(va),
                "test_rows": len(te),
                "dropped_train_rows": len(train) - len(tr),
                "dropped_validation_rows": len(val) - len(va),
                "dropped_test_rows": len(test) - len(te),
            })

            reasons = []
            if len(tr) < MIN_BASE_TRAIN_ROWS:
                reasons.append(
                    f"training_rows_below_{MIN_BASE_TRAIN_ROWS}"
                )
            if len(va) < MIN_VALIDATION_ROWS:
                reasons.append(
                    f"validation_rows_below_{MIN_VALIDATION_ROWS}"
                )
            if len(te) < MIN_TEST_ROWS:
                reasons.append("no_eligible_test_rows")

            if reasons:
                report.update(
                    status="skipped",
                    reason="; ".join(reasons),
                )
                eligibility_rows.append(report)
                print(f"  {fs}: skipped - {', '.join(reasons)}")
                continue

            trva = pd.concat([tr, va], ignore_index=False).sort_values(
                "target_date"
            )

            try:
                t_tr = (
                    tr["target"].to_numpy(dtype=float) - offset(tr)
                )
                t_all = (
                    trva["target"].to_numpy(dtype=float) - offset(trva)
                )
                X_tr = tr[cols].to_numpy(dtype=float)
                X_va = va[cols].to_numpy(dtype=float)
                X_te = te[cols].to_numpy(dtype=float)
                X_all = trva[cols].to_numpy(dtype=float)

                # Persistence baseline in the same transformed target space.
                # For level forecasting this is the last observed price; for
                # delta forecasting the corresponding baseline delta is zero.
                if config.TARGET_MODE == "delta":
                    naive_tr_target = np.zeros(len(tr), dtype=float)
                    naive_val_target = np.zeros(len(va), dtype=float)
                    naive_all_target = np.zeros(len(trva), dtype=float)
                    naive_test_target = np.zeros(len(te), dtype=float)
                elif "price_lag0" in d.columns:
                    naive_tr_target = pd.to_numeric(tr["price_lag0"], errors="coerce").to_numpy(dtype=float)
                    naive_val_target = pd.to_numeric(va["price_lag0"], errors="coerce").to_numpy(dtype=float)
                    naive_all_target = pd.to_numeric(trva["price_lag0"], errors="coerce").to_numpy(dtype=float)
                    naive_test_target = pd.to_numeric(te["price_lag0"], errors="coerce").to_numpy(dtype=float)
                else:
                    # A zero-valued persistence candidate is not valid for
                    # price-level forecasting; do not fit a stack without it.
                    raise ValueError("price_lag0 is required for persistence-aware stacking.")

                # Hyperparameters are tuned on validation data in the
                # transformed target space. Metrics below are recomputed
                # in original price-level space for fair comparison.
                bandwidth, _ = tune_grnn(
                    X_tr, t_tr,
                    X_va,
                    va["target"].to_numpy(dtype=float) - offset(va),
                )
                rf_params, _ = tune_rf(
                    X_tr, t_tr,
                    X_va,
                    va["target"].to_numpy(dtype=float) - offset(va),
                )

                # Validation predictions from base learners.
                grnn_val_model = GRNN(bandwidth).fit(X_tr, t_tr)
                rf_val_model = make_rf(rf_params).fit(X_tr, t_tr)

                val_offset = offset(va)
                y_val = va["target"].to_numpy(dtype=float)
                grnn_val_pred = grnn_val_model.predict(X_va) + val_offset
                rf_val_pred = rf_val_model.predict(X_va) + val_offset

                grnn_val_rmse = rmse(y_val, grnn_val_pred)
                rf_val_rmse = rmse(y_val, rf_val_pred)
                if not np.isfinite(grnn_val_rmse):
                    raise ValueError("GRNN validation RMSE is non-finite.")
                if not np.isfinite(rf_val_rmse):
                    raise ValueError("RF validation RMSE is non-finite.")

                # Naive validation baseline, where lag-0 price is available.
                naive_val_rmse = np.nan
                if "price_lag0" in va.columns:
                    naive_val = pd.to_numeric(
                        va["price_lag0"], errors="coerce"
                    ).to_numpy(dtype=float)
                    if np.isfinite(naive_val).all():
                        naive_val_rmse = rmse(y_val, naive_val)

                # Final independent base learners use train + validation.
                grnn_final = GRNN(bandwidth).fit(X_all, t_all)
                rf_final = make_rf(rf_params).fit(X_all, t_all)

                test_offset = offset(te)
                y_test = te["target"].to_numpy(dtype=float)
                dates = te["target_date"].to_numpy()

                grnn_test_pred = grnn_final.predict(X_te) + test_offset
                rf_test_pred = rf_final.predict(X_te) + test_offset

                add_prediction_frame(
                    prediction_frames, market, f"GRNN[{fs}]",
                    dates, y_test, grnn_test_pred,
                )
                add_prediction_frame(
                    prediction_frames, market, f"RF[{fs}]",
                    dates, y_test, rf_test_pred,
                )

                if fs == "A_lags_only" and "price_lag0" in te.columns:
                    naive_test = pd.to_numeric(
                        te["price_lag0"], errors="coerce"
                    ).to_numpy(dtype=float)
                    naive_valid = np.isfinite(naive_test)
                    if naive_valid.any():
                        add_prediction_frame(
                            prediction_frames,
                            market,
                            "Naive",
                            te.loc[naive_valid, "target_date"].to_numpy(),
                            y_test[naive_valid],
                            naive_test[naive_valid],
                        )

                # Stacking is optional per market/feature set. Its failure
                # never prevents GRNN/RF predictions from being retained.
                stack_val_rmse = np.nan
                stack_status = "ineligible"
                stack_reason = ""
                final_stack = None

                if len(tr) < MIN_STACK_TRAIN_ROWS:
                    stack_reason = (
                        f"training_rows_below_{MIN_STACK_TRAIN_ROWS}"
                    )
                elif not arima_ok:
                    stack_reason = "ARIMA_unavailable_for_four_model_stacking"
                else:
                    try:
                        arima_tr_level, arima_oof_order, arima_oof_initial = (
                            arima_meta_predictions(market, master, tr)
                        )
                        arima_tr_target = arima_tr_level - offset(tr)
                        arima_val_level = arima_val_lookup.reindex(
                            pd.to_datetime(va["target_date"])
                        ).to_numpy(dtype=float)
                        if not np.isfinite(arima_val_level).all():
                            raise RuntimeError(
                                "ARIMA validation predictions are incomplete."
                            )
                        arima_val_target = arima_val_level - offset(va)

                        validation_stack = StackedGRNNRF(
                            bandwidth, rf_params
                        ).fit(
                            X_tr, t_tr, naive_tr_target,
                            arima=arima_tr_target
                        )
                        stack_val_pred = (
                            validation_stack.predict(
                                X_va, naive_val_target,
                                arima=arima_val_target
                            ) + val_offset
                        )
                        stack_val_rmse = rmse(y_val, stack_val_pred)
                        if not np.isfinite(stack_val_rmse):
                            raise ValueError(
                                "Stack validation RMSE is non-finite."
                            )

                        arima_all_level, arima_all_order, arima_all_initial = (
                            arima_meta_predictions(market, master, trva)
                        )
                        arima_all_target = arima_all_level - offset(trva)
                        arima_test_level = arima_test_lookup.reindex(
                            pd.to_datetime(te["target_date"])
                        ).to_numpy(dtype=float)
                        if not np.isfinite(arima_test_level).all():
                            raise RuntimeError(
                                "ARIMA test predictions are incomplete for stacking."
                            )
                        arima_test_target = arima_test_level - test_offset

                        final_stack = StackedGRNNRF(
                            bandwidth, rf_params
                        ).fit(
                            X_all, t_all, naive_all_target,
                            arima=arima_all_target
                        )
                        stack_test_pred = (
                            final_stack.predict(
                                X_te, naive_test_target,
                                arima=arima_test_target
                            ) + test_offset
                        )
                        add_prediction_frame(
                            prediction_frames,
                            market,
                            f"Stack[{fs}]",
                            dates,
                            y_test,
                            stack_test_pred,
                        )
                        stack_status = "completed"
                    except Exception as exc:
                        stack_status = "failed"
                        stack_reason = f"{type(exc).__name__}: {exc}"
                        print(f"  {fs}: stacking failed - {stack_reason}")

                # Best validation model is recorded transparently; this does
                # not replace the separate GRNN/RF/Stack test predictions.
                candidate_scores = {
                    "GRNN": grnn_val_rmse,
                    "RF": rf_val_rmse,
                }
                if np.isfinite(naive_val_rmse):
                    candidate_scores["Naive"] = float(naive_val_rmse)
                if np.isfinite(stack_val_rmse):
                    candidate_scores["Stack"] = stack_val_rmse
                best_validation_model = min(
                    candidate_scores, key=candidate_scores.get
                )
                best_validation_rmse = float(
                    candidate_scores[best_validation_model]
                )

                validation_rows.append({
                    "market": market,
                    "feature_set": fs,
                    "grnn_val_rmse": float(grnn_val_rmse),
                    "rf_val_rmse": float(rf_val_rmse),
                    "stack_val_rmse": (
                        float(stack_val_rmse)
                        if np.isfinite(stack_val_rmse) else np.nan
                    ),
                    "naive_val_rmse": (
                        float(naive_val_rmse)
                        if np.isfinite(naive_val_rmse) else np.nan
                    ),
                    "best_validation_model": best_validation_model,
                    "best_val_rmse": best_validation_rmse,
                    "stack_status": stack_status,
                    "n_train": len(tr),
                    "n_validation": len(va),
                    "n_test": len(te),
                    "n_features": len(cols),
                })

                for feature, importance in zip(
                    cols, rf_final.feature_importances_
                ):
                    importance_rows.append({
                        "market": market,
                        "feature_set": fs,
                        "feature": feature,
                        "rf_importance": float(importance),
                    })

                tuning[f"{market}|{fs}"] = {
                    "status": "completed",
                    "stack_status": stack_status,
                    "stack_reason": stack_reason,
                    "grnn_bandwidth": float(bandwidth),
                    "rf_params": rf_params,
                    "grnn_val_rmse_price_level": float(grnn_val_rmse),
                    "rf_val_rmse_price_level": float(rf_val_rmse),
                    "stack_val_rmse_price_level": (
                        float(stack_val_rmse)
                        if np.isfinite(stack_val_rmse) else None
                    ),
                    "naive_val_rmse_price_level": (
                        float(naive_val_rmse)
                        if np.isfinite(naive_val_rmse) else None
                    ),
                    "best_validation_model": best_validation_model,
                    "best_validation_rmse": best_validation_rmse,
                    "meta_coefficients": (
                        final_stack.weights_ if final_stack is not None else None
                    ),
                    "arima_meta_oof_order": (
                        arima_all_order if final_stack is not None else None
                    ),
                    "arima_meta_oof_initial_rows": (
                        int(arima_all_initial) if final_stack is not None else None
                    ),
                    "n_base_training_samples": (
                        final_stack.n_base_samples_
                        if final_stack is not None else None
                    ),
                    "n_meta_training_samples": (
                        final_stack.n_meta_samples_
                        if final_stack is not None else None
                    ),
                    "n_final_training_samples": len(trva),
                    "n_features": len(cols),
                    "test_predictions": len(te),
                }

                report.update({
                    "status": "completed",
                    "reason": "",
                    "stack_status": stack_status,
                    "stack_reason": stack_reason,
                    "grnn_val_rmse": float(grnn_val_rmse),
                    "rf_val_rmse": float(rf_val_rmse),
                    "stack_val_rmse": (
                        float(stack_val_rmse)
                        if np.isfinite(stack_val_rmse) else np.nan
                    ),
                })
                eligibility_rows.append(report)

                stack_display = (
                    f"{stack_val_rmse:.3f}"
                    if np.isfinite(stack_val_rmse)
                    else f"not available ({stack_reason})"
                )
                print(
                    f"  {fs}: base models completed | "
                    f"train={len(tr)}, val={len(va)}, test={len(te)} | "
                    f"GRNN RMSE={grnn_val_rmse:.3f}, "
                    f"RF RMSE={rf_val_rmse:.3f}, "
                    f"Stack RMSE={stack_display}"
                )

            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                report.update(status="failed", reason=reason)
                eligibility_rows.append(report)
                tuning[f"{market}|{fs}"] = {
                    "status": "failed",
                    "reason": reason,
                }
                print(f"  {fs}: failed - {reason}")

    # ------------------------------------------------------------------
    # Save training diagnostics and coverage before feature-set selection.
    # ------------------------------------------------------------------
    eligibility = pd.DataFrame(eligibility_rows)
    expected_pairs = {(m, fs) for m in markets for fs in FEATURE_SETS}
    actual_pairs = set(zip(
        eligibility.get("market", []),
        eligibility.get("feature_set", []),
    ))
    if actual_pairs != expected_pairs:
        raise AssertionError(
            "Eligibility report has missing/extra market-feature-set pairs: "
            f"missing={sorted(expected_pairs - actual_pairs)}, "
            f"extra={sorted(actual_pairs - expected_pairs)}"
        )

    save_csv(
        eligibility,
        config.REPORTS_DIR / "training_eligibility.csv",
    )

    coverage_rows = []
    for market in all_markets:
        rows = eligibility[eligibility["market"] == market]
        completed = int((rows["status"] == "completed").sum())
        skipped = int((rows["status"] == "skipped").sum())
        failed = int((rows["status"] == "failed").sum())
        stack_completed = int((rows["stack_status"] == "completed").sum())
        stack_ineligible = int((rows["stack_status"] == "ineligible").sum())

        if market not in markets:
            status = "not_requested"
        elif completed:
            status = "base_models_completed"
        else:
            status = "no_base_model_completed"

        coverage_rows.append({
            "market": market,
            "requested_in_this_run": market in markets,
            "feature_sets_base_completed": completed,
            "feature_sets_skipped": skipped,
            "feature_sets_failed": failed,
            "feature_sets_stack_completed": stack_completed,
            "feature_sets_stack_ineligible": stack_ineligible,
            "status": status,
        })

    coverage = pd.DataFrame(coverage_rows)
    save_csv(
        coverage,
        config.REPORTS_DIR / "training_market_coverage.csv",
    )
    save_csv(
        pd.DataFrame(arima_status_rows),
        config.REPORTS_DIR / "training_arima_coverage.csv",
    )

    if not prediction_frames:
        write_json({
            "status": "no_predictions_generated",
            "reason": "Inspect training_eligibility.csv.",
            "markets_in_registry": all_markets,
            "markets_in_this_run": markets,
        }, config.RESULTS_DIR / "final_choice.json")
        raise RuntimeError(
            "No predictions generated. Eligibility and coverage reports saved."
        )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions["target_date"] = pd.to_datetime(predictions["target_date"])
    key = ["market", "model", "target_date"]
    if predictions.duplicated(key).any():
        duplicates = predictions.loc[
            predictions.duplicated(key, keep=False), key
        ].head(20)
        raise ValueError(
            "Duplicate market-model-target_date predictions generated:\n"
            + duplicates.to_string(index=False)
        )

    save_csv(
        predictions,
        config.RESULTS_DIR / "predictions_test.csv",
    )
    write_json(tuning, config.RESULTS_DIR / "tuning.json")

    val = pd.DataFrame(validation_rows)
    save_csv(val, config.RESULTS_DIR / "val_scores.csv")

    importance = pd.DataFrame(importance_rows)
    if importance.empty:
        importance_summary = pd.DataFrame(
            columns=["feature_set", "feature", "rf_importance"]
        )
    else:
        importance_summary = (
            importance.groupby(
                ["feature_set", "feature"], as_index=False
            )["rf_importance"]
            .mean()
            .sort_values("rf_importance", ascending=False)
        )
    save_csv(
        importance_summary,
        config.RESULTS_DIR / "feature_importance.csv",
    )

    # ------------------------------------------------------------------
    # Feature-set selection: same stacking-eligible markets for every set.
    # Use stack RMSE / naive RMSE to reduce cross-market scale bias.
    # ------------------------------------------------------------------
    if val.empty:
        common_markets = set()
        by_fs = pd.Series(dtype=float)
        selection_status = "blocked_no_validation_results"
    else:
        stack_completed = val[val["stack_status"] == "completed"].copy()
        completed_by_fs = {
            fs: set(
                stack_completed.loc[
                    stack_completed["feature_set"] == fs, "market"
                ].unique()
            )
            for fs in FEATURE_SETS
        }

        common_markets = set(markets)
        for fs in FEATURE_SETS:
            common_markets &= completed_by_fs[fs]

        required_common = int(np.ceil(
            len(markets) * MIN_FEATURE_SELECTION_MARKET_COVERAGE
        ))

        common_val = stack_completed[
            stack_completed["market"].isin(common_markets)
        ].copy()

        if not common_val.empty:
            denominator = pd.to_numeric(
                common_val["naive_val_rmse"], errors="coerce"
            )
            # A zero naive RMSE (e.g. Champua's six constant validation
            # observations) makes a ratio undefined. Exclude that market from
            # relative feature-set scoring rather than substituting a fake
            # denominator that can make a poor stack appear competitive.
            valid_scale = np.isfinite(denominator) & (denominator > 1e-8)
            common_val = common_val.loc[valid_scale].copy()
            denominator = denominator.loc[valid_scale]
            common_val["stack_nrmse_vs_naive"] = (
                common_val["stack_val_rmse"] / denominator
            )
            by_fs = (
                common_val.groupby("feature_set")[
                    "stack_nrmse_vs_naive"
                ].mean()
                .reindex(list(FEATURE_SETS))
            ).dropna().sort_values()
        else:
            by_fs = pd.Series(dtype=float)

        if len(common_markets) >= required_common and len(by_fs) == len(FEATURE_SETS):
            selection_status = "completed"
        elif len(common_markets) > 0 and len(by_fs) > 0:
            selection_status = "provisional_insufficient_common_coverage"
        else:
            selection_status = "fallback_no_common_stack_population"

    if args.final_feature_set:
        final_fs = args.final_feature_set
        if final_fs not in FEATURE_SETS:
            raise ValueError(f"Unknown feature set: {final_fs}")
        selection_method = "user_supplied_final_feature_set"
    elif not by_fs.empty:
        final_fs = str(by_fs.index[0])
        selection_method = "lowest_mean_market_normalised_stack_rmse"
    else:
        final_fs = (
            FALLBACK_FEATURE_SET
            if FALLBACK_FEATURE_SET in FEATURE_SETS
            else list(FEATURE_SETS)[-1]
        )
        selection_method = "documented_fallback_no_valid_stack_selection"

    completed_by_fs = {
        fs: set(
            val.loc[
                (val["feature_set"] == fs)
                & (val["stack_status"] == "completed"),
                "market",
            ].unique()
        ) if not val.empty else set()
        for fs in FEATURE_SETS
    }
    fs_coverage = {
        fs: {
            "stack_completed_markets": len(completed_by_fs[fs]),
            "markets_in_this_run": len(markets),
            "coverage_fraction": (
                len(completed_by_fs[fs]) / len(markets)
                if markets else 0.0
            ),
        }
        for fs in FEATURE_SETS
    }

    write_json({
        "status": "completed" if not predictions.empty else "no_predictions",
        "selection_status": selection_status,
        "final_feature_set": final_fs,
        "selection_method": selection_method,
        "mean_market_normalised_stack_rmse_by_feature_set": (
            by_fs.to_dict() if not by_fs.empty else {}
        ),
        "common_stacking_markets": sorted(common_markets),
        "common_stacking_market_count": len(common_markets),
        "required_common_markets": int(np.ceil(
            len(markets) * MIN_FEATURE_SELECTION_MARKET_COVERAGE
        )),
        "minimum_coverage_fraction": MIN_FEATURE_SELECTION_MARKET_COVERAGE,
        "feature_set_coverage": fs_coverage,
        "markets_in_registry": all_markets,
        "markets_in_this_run": markets,
        "is_partial_market_run": set(markets) != set(all_markets),
        "target_mode": config.TARGET_MODE,
        "arima_run": bool(arima_ok),
        "arima_import_error": arima_import_error or None,
        "ensemble_method": "chronological_oos_convex_grnn_rf_arima_persistence_stacking",
        "meta_learner": "nonnegative_least_squares_simplex_no_intercept",
        "minimum_base_training_rows": MIN_BASE_TRAIN_ROWS,
        "minimum_stack_training_rows": MIN_STACK_TRAIN_ROWS,
    }, config.RESULTS_DIR / "final_choice.json")

    print("\nSTAGE 9 - TRAINING SUMMARY")
    print(f"Markets in registry: {len(all_markets)}")
    print(f"Markets processed: {len(markets)}")
    print(f"Test prediction rows: {len(predictions):,}")
    print("\nBase-model / stacking eligibility:")
    print(
        eligibility.groupby(
            ["feature_set", "status", "stack_status"]
        ).size().to_string()
    )
    print("\nMarket coverage:")
    print(coverage.to_string(index=False))
    print(
        f"\nCommon stacking markets: {len(common_markets)}/{len(markets)}"
    )
    print(f"Feature selection status: {selection_status}")
    if not by_fs.empty:
        print("\nMean market-normalised stack RMSE by feature set:")
        print(by_fs.round(4).to_string())
    print(f"\nSelected final feature set: {final_fs}")
    print(f"ARIMA available: {arima_ok}")
    if not arima_ok:
        print(f"ARIMA import issue: {arima_import_error}")
    print("\nOutputs:")
    print("  data/results/predictions_test.csv")
    print("  data/results/tuning.json")
    print("  data/results/val_scores.csv")
    print("  data/results/feature_importance.csv")
    print("  data/results/final_choice.json")
    print("  data/reports/training_eligibility.csv")
    print("  data/reports/training_market_coverage.csv")
    print("  data/reports/training_arima_coverage.csv")


if __name__ == "__main__":
    main()

