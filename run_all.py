"""Run the whole pipeline in order, stopping at the first failure.
    python run_all.py                       # real data in ./data/raw
    python run_all.py --root data_synthetic --quick      # smoke test on synthetic raw data (python make_synthetic_data.py first)
    python run_all.py --from-stage 7        # re-run from feature engineering onwards
Stages 1-5 happen BEFORE the master dataset is trusted (clean x3, merge, validate); 6-13 happen AFTER it."""
import argparse, os, subprocess, sys, time
from pathlib import Path


STAGES = [
    "01_preprocess_price_arrival",
    "02_preprocess_weather",
    "03_preprocess_market_geo",
    "04_merge_master_dataset",
    "05_validate_master",
    "06_eda",
    "07_feature_engineering",
    "08_split_data",
    "09_train_models",
    "10_evaluate_models",
    "11_fair_model_comparison",
    "12_ablation_experiments",
    "13_export_final_model",
    "14_recommender_backtest",
]



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="data folder (default ./data)")
    ap.add_argument("--quick", action="store_true", help="smaller grids/fewer trees: smoke tests only")
    ap.add_argument("--from-stage", type=int, default=1)
    ap.add_argument("--to-stage", type=int, default=len(STAGES))
    ap.add_argument("--markets", nargs="*", default=None, help="passed to stage 9 (train on a subset of markets)")
    a = ap.parse_args()
    here = Path(__file__).parent
    env = dict(os.environ)
    if a.root:
        env["AGRI_DATA_ROOT"] = str((here / a.root).resolve())
    if a.quick:
        env["AGRI_QUICK"] = "1"
    for i, name in enumerate(STAGES, 1):
        if not (a.from_stage <= i <= a.to_stage):
            continue
        cmd = [sys.executable, str(here / f"{name}.py")] + (["--markets"] + a.markets if (name.startswith("09") and a.markets) else [])
        print(f"\n===== STAGE {i}: {name} =====", flush=True)
        t0 = time.time()
        if subprocess.run(cmd, env=env, cwd=here).returncode != 0:
            sys.exit(f"Stage {i} ({name}) failed - stopping.")
        print(f"  ({time.time() - t0:.0f}s)")
    print("\nAll requested stages finished.")


if __name__ == "__main__":
    main()
