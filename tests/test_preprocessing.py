"""Runs stages 1-5 on a small raw dataset with KNOWN defects and checks each defect is handled.  python tests/test_preprocessing.py"""
import os, subprocess, sys, tempfile, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import config

days = pd.date_range(config.START_DATE, config.END_DATE, freq="D")


def run(stage, root):
    env = dict(os.environ, AGRI_DATA_ROOT=str(root))
    r = subprocess.run([sys.executable, str(HERE / f"{stage}.py")], env=env, cwd=HERE, capture_output=True, text=True)
    return r


def build(root):
    raw = root / "raw"; raw.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for m in ("A", "B", "C"):
        d = pd.DataFrame({"market": m, "date": days, "min_price": 900., "max_price": 1300., "modal_price": 1000 + rng.normal(0, 20, len(days)), "arrival_tonnes": 5.})
        rows.append(d)
    p = pd.concat(rows)
    gap = (p["market"] == "A") & p["date"].between("2022-01-10", "2022-01-12")          # 3-day gap in A  -> must be imputed + flagged
    p = p[~gap]
    dup = p[(p["market"] == "B")].iloc[[10]]                                              # duplicate row in B
    p = pd.concat([p, dup, pd.DataFrame({"market": ["B"], "date": [pd.Timestamp("2019-01-01")], "min_price": 1, "max_price": 2, "modal_price": 5, "arrival_tonnes": 1})])
    p.loc[(p["market"] == "B") & (p["date"] == "2022-05-05"), "modal_price"] = -10        # invalid price -> NaN -> imputed
    p.to_csv(raw / "price_arrival_raw.csv", index=False)
    w = pd.DataFrame({"station": "W1", "date": days, "rainfall_mm": 2.0, "temp_max_c": 33., "temp_min_c": 23.})
    w.loc[5, "temp_max_c"] = 120.                                                          # impossible temperature
    w.to_csv(raw / "weather_raw.csv", index=False)
    pd.DataFrame({"market": ["A", "B", "C"], "district": "D", "state": "Odisha", "latitude": [20.0, 20.1, 20.5],
                  "longitude": [84.0, 84.2, 85.0], "weather_station": "W1"}).to_csv(raw / "markets_raw.csv", index=False)


def main():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        build(root)
        for s in ("01_preprocess_price_arrival", "02_preprocess_weather", "03_preprocess_market_geo", "04_merge_master_dataset", "05_validate_master"):
            r = run(s, root)
            assert r.returncode == 0, f"{s} failed:\n{r.stdout}\n{r.stderr}"
        price = pd.read_csv(root / "interim/price_arrival_clean.csv", parse_dates=["date"])
        log = json.load(open(root / "reports/price_cleaning_log.json"))
        assert log["rows_outside_study_window_dropped"] == 1, "out-of-window row must be dropped"
        assert log["modal_price_nonpositive_set_nan"] == 1, "negative price must be set to NaN"
        assert log["rows_in_duplicate_market_date_groups"] == 2, "duplicate pair must be detected"
        assert not price.duplicated(["market", "date"]).any()
        a = price[(price["market"] == "a") & price["date"].between("2022-01-10", "2022-01-12")]
        assert len(a) == 3 and a["price_imputed"].all() and a["price"].isna().all(), "missing target prices must remain missing and flagged"
        assert (price.loc[price["price"].notna(), "price"] > 0).all()
        wx = pd.read_csv(root / "interim/weather_clean.csv")
        assert wx["temp_max_c"].max() < 60, "impossible temperature must be removed"
        assert wx["temp_imputed"].sum() >= 1
        assert wx["temp_max_c"].notna().all(), "past-only fill should recover the isolated missing weather value"
        master = pd.read_csv(root / "processed/master_dataset.csv", parse_dates=["date"])
        assert len(master) == 3 * len(days) and master["market"].nunique() == 3
        assert not master.duplicated(["market", "date"]).any() and master["rainfall_mm"].notna().all()
        assert json.load(open(root / "reports/master_validation.json"))["passed"]
        nb = pd.read_csv(root / "interim/market_neighbours.csv")
        assert (nb.groupby("market").size() == config.N_NEIGHBOURS).all()
        assert nb.loc[nb["market"] == "a", "neighbour"].iloc[0] == "b", "nearest neighbour of A must be B"
        # a broken master dataset must make stage 5 FAIL (the quality gate really gates)
        master.loc[3, "price"] = -1
        master.to_csv(root / "processed/master_dataset.csv", index=False)
        assert run("05_validate_master", root).returncode != 0, "validation must fail on a negative price"
    print("PASS preprocessing tests (cleaning, imputation flags, merge, neighbours, quality gate)")


if __name__ == "__main__":
    main()
