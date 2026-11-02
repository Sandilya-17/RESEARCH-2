"""
Runs everything needed for the paper's results section:
  - main_hierarchical (your method) x each seed in config.SEEDS
  - baseline_fedavg_plain x each seed
  - baseline_local_only x each seed
Then evaluates each on its test set, and builds ONE final comparison table
(mean +/- std across seeds, per client, per method) saved to
outputs/final_comparison_table.csv -- this is the table for your paper.

Run this after data_prep.py has been run once.

Usage:
    python3 src/run_all_experiments.py
"""
import os
import sys
import subprocess
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

PY = sys.executable
SRC = os.path.dirname(os.path.abspath(__file__))

TRAIN_SCRIPTS = {
    "main_hierarchical": os.path.join(SRC, "train.py"),
    "baseline_fedavg_plain": os.path.join(SRC, "train_baseline_fedavg.py"),
    "baseline_fedprox": os.path.join(SRC, "train_baseline_fedprox.py"),
    "baseline_local_only": os.path.join(SRC, "train_baseline_local.py"),
}


def run(cmd):
    print(f"\n$ {' '.join(cmd)}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"[ERROR] Command failed: {' '.join(cmd)}")
        sys.exit(1)


def main():
    for experiment, script in TRAIN_SCRIPTS.items():
        for seed in cfg.SEEDS:
            dirs = cfg.experiment_dirs(experiment, seed)
            done_marker = os.path.join(dirs["logs"], "test_metrics.csv")
            if os.path.exists(done_marker):
                print(f"[SKIP] {experiment} seed={seed} already has test_metrics.csv")
                continue

            run([PY, script, "--seed", str(seed)])
            run([PY, os.path.join(SRC, "evaluate.py"), "--experiment", experiment, "--seed", str(seed)])

    # ---- Aggregate everything into one comparison table ----
    all_rows = []
    for experiment in TRAIN_SCRIPTS.keys():
        for seed in cfg.SEEDS:
            dirs = cfg.experiment_dirs(experiment, seed)
            path = os.path.join(dirs["logs"], "test_metrics.csv")
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            df["experiment"] = experiment
            all_rows.append(df)

    full = pd.concat(all_rows, ignore_index=True)
    full_path = os.path.join(cfg.OUTPUT_DIR, "all_runs_raw.csv")
    full.to_csv(full_path, index=False)
    print(f"\nAll raw per-seed results saved to {full_path}")

    metric_cols = [c for c in full.columns if c not in ("client", "seed", "experiment")]
    agg = full.groupby(["experiment", "client"])[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    agg = agg.reset_index()
    agg_path = os.path.join(cfg.OUTPUT_DIR, "final_comparison_table.csv")
    agg.to_csv(agg_path, index=False)

    print(f"\n=== FINAL COMPARISON TABLE (mean +/- std across {len(cfg.SEEDS)} seeds) ===")
    print(agg.to_string(index=False))
    print(f"\nSaved to {agg_path}  <-- use this table in your paper")


if __name__ == "__main__":
    main()
