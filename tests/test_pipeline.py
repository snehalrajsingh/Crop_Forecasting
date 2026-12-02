"""Sanity tests. Run:  python tests/test_pipeline.py   (plain asserts; no pytest needed)"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import config
from features import make_xy, FEATURE_SETS
from models import GRNN, StackedGRNNRF
from evaluate import metrics, dm_test


def toy():
    idx = pd.date_range("2020-01-01", periods=60, freq="D")
    rng = np.random.default_rng(0)
    pw = pd.DataFrame({"A": 100 + rng.normal(0, 5, 60).cumsum(), "B": 120 + rng.normal(0, 5, 60).cumsum()}, index=idx)
    rw = pd.DataFrame(rng.exponential(2, (60, 2)), index=idx, columns=["A", "B"])
    tw = pd.DataFrame(rng.normal(28, 2, (60, 2)), index=idx, columns=["A", "B"])
    return pw, rw, tw


def test_no_future_leakage():
    pw, rw, tw = toy()
    groups = FEATURE_SETS["E_full"]
    X, y, td = make_xy("A", groups, pw, rw, tw, {"A": ["B"]})
    t = X.index[20]
    pw2, rw2, tw2 = pw.copy(), rw.copy(), tw.copy()
    later = pw.index > t
    pw2.loc[later] += 999; rw2.loc[later] += 999; tw2.loc[later] += 999       # corrupt EVERYTHING after day t
    X2, _, _ = make_xy("A", groups, pw2, rw2, tw2, {"A": ["B"]})
    assert np.allclose(X.loc[t].values, X2.loc[t].values), "features at day t changed when the future changed -> leakage"
    assert y.loc[t] == pw.loc[t + pd.Timedelta(days=1), "A"], "target must be the price on the next day"
    assert td.loc[t] == t + pd.Timedelta(days=1)


def test_missing_target_is_not_imputed_and_lags_are_causal():
    pw, rw, tw = toy()
    gap_day = pw.index[30]
    pw.loc[gap_day, "A"] = np.nan
    X, y, _ = make_xy("A", FEATURE_SETS["A_lags_only"], pw, rw, tw, {})
    # The missing day itself is not a valid next-day target for the preceding row.
    assert pd.isna(y.loc[pw.index[29]])
    # Later lag features may carry the last known observation forward, but never backfill.
    assert X.loc[pw.index[30], "price_lag0"] == pw.loc[pw.index[29], "A"]
    assert pd.isna(X.loc[pw.index[30], "price_lag1"]) is False


def test_grnn_matches_bruteforce():
    rng = np.random.default_rng(1)
    X, y, Q = rng.normal(size=(50, 3)), rng.normal(size=50), rng.normal(size=(5, 3))
    g = GRNN(0.5).fit(X, y)
    Xs, Qs = (X - X.mean(0)) / X.std(0), (Q - X.mean(0)) / X.std(0)
    sigma = 0.5 * np.sqrt(3)
    brute = []
    for q in Qs:
        w = np.exp(-((Xs - q) ** 2).sum(1) / (2 * sigma ** 2))
        brute.append((w * y).sum() / w.sum())
    assert np.allclose(g.predict(Q), brute)


def test_metrics_and_dm():
    y = np.array([100., 200., 300.]); p = np.array([110., 190., 330.])
    m = metrics(y, p)
    assert np.isclose(m["MAE"], 50 / 3) and np.isclose(m["ME"], (-10 + 10 - 30) / 3)
    assert np.isclose(m["MAPE"], np.mean([0.1, 0.05, 0.1]) * 100)
    mz = metrics(np.array([0., 100.]), np.array([5., 110.]))
    assert np.isclose(mz["MAPE"], 10.0) and mz["n_mape"] == 1
    rng = np.random.default_rng(2)
    y = rng.normal(0, 1, 500); good = y + rng.normal(0, 0.1, 500); bad = y + rng.normal(0, 1, 500)
    assert dm_test(y, good, bad)[1] < 0.01       # clearly better model -> small p
    assert dm_test(y, bad, good)[1] > 0.99


def test_stack_weights_nonnegative_and_fits():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 4)); y = X[:, 0] * 3 + rng.normal(0, .1, 300)
    config.RF_ESTIMATORS = 20
    s = StackedGRNNRF(0.5, {"max_features": 1.0, "min_samples_leaf": 1}).fit(X, y)
    assert s.weights_["GRNN"] >= 0 and s.weights_["RF"] >= 0
    assert s.predict(X[:5]).shape == (5,)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
