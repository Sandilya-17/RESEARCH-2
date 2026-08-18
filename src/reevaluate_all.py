"""
reevaluate_all.py

Re-runs evaluate.py for every experiment/seed combo that already has a
checkpoint, using the fixed macro-F1 (see federated.py diff). Does NOT
retrain anything -- just re-scores existing checkpoints, so this is fast.

Run from project root:
    python3 src/reevaluate_all.py
"""
import os
import sys
import subprocess

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

PY = sys.executable
SRC = os.path.dirname(os.path.abspath(__file__))

EXPERIMENTS = ["main_hierarchical", "baseline_fedavg_plain", "baseline_local_only", "baseline_fedprox"]


def main():
    for experiment in EXPERIMENTS:
        for seed in cfg.SEEDS:
            dirs = cfg.experiment_dirs(experiment, seed)
            ckpt_dir = dirs["checkpoints"]
            if not os.path.isdir(ckpt_dir) or not os.listdir(ckpt_dir):
                print(f"[SKIP] {experiment} seed={seed} -- no checkpoint found")
                continue
            cmd = [PY, os.path.join(SRC, "evaluate.py"), "--experiment", experiment, "--seed", str(seed)]
            print(f"\n$ {' '.join(cmd)}")
            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"[ERROR] {experiment} seed={seed} failed")

    print("\nDone re-evaluating. Now rebuild the tables:")
    print("  python3 src/run_all_experiments.py   # rebuilds final_comparison_table.csv (skips training)")
    print("  python3 src/stats_analysis.py        # rebuilds corrected significance tests")


if __name__ == "__main__":
    main()
