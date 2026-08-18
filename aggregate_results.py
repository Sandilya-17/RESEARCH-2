"""
aggregate_results.py

Run this from inside your FedMedFusion 3 project root:
    python3 aggregate_results.py

It scans outputs/*/seed_*/logs/test_metrics.csv, computes mean±std per
experiment per client (and pooled across clients), and runs a paired
t-test comparing main_hierarchical against each baseline (paired on seed).

Output:
    outputs/aggregated_summary.csv   -> mean/std table
    outputs/significance_tests.csv   -> paired t-test results
    Also prints both to the terminal.
"""

import os
import glob
import pandas as pd
import numpy as np
from scipy import stats

OUTPUT_DIR = "outputs"

def load_all_metrics():
    rows = []
    pattern = os.path.join(OUTPUT_DIR, "*", "seed_*", "logs", "test_metrics.csv")
    for path in glob.glob(pattern):
        parts = path.split(os.sep)
        # outputs/<experiment>/seed_<N>/logs/test_metrics.csv
        experiment = parts[-4]
        df = pd.read_csv(path)
        df["experiment"] = experiment
        rows.append(df)
    if not rows:
        raise SystemExit(f"No test_metrics.csv files found under {OUTPUT_DIR}/. "
                          f"Run this script from your project root.")
    return pd.concat(rows, ignore_index=True)


def summarize(df):
    metric_cols = [c for c in df.columns if c not in ("client", "seed", "experiment")]

    # Per experiment, per client: mean ± std across seeds
    per_client = (
        df.groupby(["experiment", "client"])[metric_cols]
        .agg(["mean", "std", "count"])
    )

    # Per experiment pooled across clients and seeds
    pooled = (
        df.groupby(["experiment"])[metric_cols]
        .agg(["mean", "std", "count"])
    )

    return per_client, pooled


def paired_ttests(df, main_name="main_hierarchical"):
    """
    Paired t-test per client per metric: main_hierarchical vs each baseline,
    paired on seed. Requires matching seeds across the two experiments.
    """
    metric_cols = [c for c in df.columns if c not in ("client", "seed", "experiment")]
    experiments = df["experiment"].unique().tolist()
    baselines = [e for e in experiments if e != main_name]

    results = []
    for baseline in baselines:
        for client in df["client"].unique():
            main_df = df[(df.experiment == main_name) & (df.client == client)].set_index("seed")
            base_df = df[(df.experiment == baseline) & (df.client == client)].set_index("seed")
            common_seeds = main_df.index.intersection(base_df.index)
            if len(common_seeds) < 2:
                continue  # can't run a t-test with < 2 paired samples
            for metric in metric_cols:
                if metric not in main_df.columns or metric not in base_df.columns:
                    continue
                a = main_df.loc[common_seeds, metric].dropna()
                b = base_df.loc[common_seeds, metric].dropna()
                common = a.index.intersection(b.index)
                if len(common) < 2:
                    continue
                a, b = a.loc[common], b.loc[common]
                try:
                    t_stat, p_val = stats.ttest_rel(a, b)
                except Exception:
                    continue
                results.append({
                    "baseline": baseline,
                    "client": client,
                    "metric": metric,
                    "n_seeds": len(common),
                    "main_mean": a.mean(),
                    "baseline_mean": b.mean(),
                    "diff": a.mean() - b.mean(),
                    "t_stat": t_stat,
                    "p_value": p_val,
                    "significant_p<0.05": p_val < 0.05 if not np.isnan(p_val) else None,
                })
    return pd.DataFrame(results)


def main():
    df = load_all_metrics()
    print(f"Loaded {len(df)} rows across experiments: {sorted(df['experiment'].unique())}")
    print(f"Columns found: {list(df.columns)}\n")

    missing_fine = df[df["experiment"] != "baseline_fedavg_plain"] if "fine_accuracy" not in df.columns else None
    if "fine_accuracy" not in df.columns:
        print("WARNING: no experiment has fine_accuracy at all. Check your logging.")
    else:
        for exp in df["experiment"].unique():
            sub = df[df.experiment == exp]
            if sub["fine_accuracy"].isna().all():
                print(f"NOTE: '{exp}' has no fine_accuracy values — "
                      f"this experiment needs to be patched/rerun before it's comparable.\n")

    per_client, pooled = summarize(df)

    per_client_flat = per_client.copy()
    per_client_flat.columns = ["_".join(c) for c in per_client_flat.columns]
    per_client_flat = per_client_flat.reset_index()

    pooled_flat = pooled.copy()
    pooled_flat.columns = ["_".join(c) for c in pooled_flat.columns]
    pooled_flat = pooled_flat.reset_index()

    ttest_df = paired_ttests(df)

    per_client_flat.to_csv(os.path.join(OUTPUT_DIR, "aggregated_per_client.csv"), index=False)
    pooled_flat.to_csv(os.path.join(OUTPUT_DIR, "aggregated_pooled.csv"), index=False)
    ttest_df.to_csv(os.path.join(OUTPUT_DIR, "significance_tests.csv"), index=False)

    print("=" * 70)
    print("POOLED SUMMARY (mean ± std across all clients & seeds)")
    print("=" * 70)
    print(pooled_flat.to_string(index=False))

    print("\n" + "=" * 70)
    print("SIGNIFICANCE TESTS (main_hierarchical vs each baseline, paired on seed)")
    print("=" * 70)
    if len(ttest_df):
        print(ttest_df.to_string(index=False))
    else:
        print("No valid paired comparisons found (need >=2 matching seeds per client/metric).")

    print(f"\nSaved:\n"
          f"  {OUTPUT_DIR}/aggregated_per_client.csv\n"
          f"  {OUTPUT_DIR}/aggregated_pooled.csv\n"
          f"  {OUTPUT_DIR}/significance_tests.csv")


if __name__ == "__main__":
    main()
