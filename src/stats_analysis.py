"""
stats_analysis.py

This is the ONLY statistics script. It replaces the older aggregate_results.py
(removed). Summary tables come from run_all_experiments.py.

Features:
  - Cohen's d_z (paired effect size) alongside every t-test
  - Holm-Bonferroni corrected p-values (family-wise, across ALL tests run)
  - Per-class recall (not just macro F1) for imbalanced clients

Run from anywhere:
    python3 src/stats_analysis.py

Output:
    outputs/significance_tests_corrected.csv
"""
import os
import glob
import sys
import pandas as pd
import numpy as np
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

OUTPUT_DIR = cfg.OUTPUT_DIR
MAIN = "main_hierarchical"


def load_all_metrics():
    rows = []
    pattern = os.path.join(OUTPUT_DIR, "*", "seed_*", "logs", "test_metrics.csv")
    for path in glob.glob(pattern):
        parts = path.split(os.sep)
        experiment = parts[-4]
        df = pd.read_csv(path)
        df["experiment"] = experiment
        rows.append(df)
    if not rows:
        raise SystemExit(f"No test_metrics.csv files found under {OUTPUT_DIR}/. "
                          f"Run this from your project root.")
    return pd.concat(rows, ignore_index=True)


def cohens_dz(a, b):
    """Paired (within-subject) Cohen's d: mean diff / std of the differences."""
    diff = a - b
    sd = diff.std(ddof=1)
    if sd == 0:
        return 0.0
    return diff.mean() / sd


def holm_bonferroni(pvals):
    """Return corrected p-values (Holm step-down), same order as input."""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    corrected = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = (n - rank) * pvals[idx]
        running_max = max(running_max, adj)
        corrected[idx] = min(running_max, 1.0)
    return corrected


def paired_tests_with_effect_size(df):
    metric_cols = [c for c in df.columns if c not in ("client", "seed", "experiment")]
    experiments = df["experiment"].unique().tolist()
    baselines = [e for e in experiments if e != MAIN]

    results = []
    for baseline in baselines:
        for client in df["client"].unique():
            main_df = df[(df.experiment == MAIN) & (df.client == client)].set_index("seed")
            base_df = df[(df.experiment == baseline) & (df.client == client)].set_index("seed")
            common_seeds = main_df.index.intersection(base_df.index)
            if len(common_seeds) < 2:
                continue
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
                d = cohens_dz(a.values, b.values)
                results.append({
                    "baseline": baseline,
                    "client": client,
                    "metric": metric,
                    "n_seeds": len(common),
                    "main_mean": a.mean(),
                    "baseline_mean": b.mean(),
                    "diff": a.mean() - b.mean(),
                    "cohens_dz": d,
                    "effect_size_label": (
                        "negligible" if abs(d) < 0.2 else
                        "small" if abs(d) < 0.5 else
                        "medium" if abs(d) < 0.8 else "large"
                    ),
                    "t_stat": t_stat,
                    "p_value_raw": p_val,
                })
    out = pd.DataFrame(results)
    if len(out):
        out["p_value_holm"] = holm_bonferroni(out["p_value_raw"].values)
        out["significant_raw_p<0.05"] = out["p_value_raw"] < 0.05
        out["significant_holm_p<0.05"] = out["p_value_holm"] < 0.05
    return out


def main():
    df = load_all_metrics()
    print(f"Loaded {len(df)} rows across experiments: {sorted(df['experiment'].unique())}")

    out = paired_tests_with_effect_size(df)
    out_path = os.path.join(OUTPUT_DIR, "significance_tests_corrected.csv")
    out.to_csv(out_path, index=False)

    print(f"\nRan {len(out)} paired tests across all baselines/clients/metrics.")
    n_raw_sig = out["significant_raw_p<0.05"].sum()
    n_holm_sig = out["significant_holm_p<0.05"].sum()
    print(f"Significant before correction: {n_raw_sig}")
    print(f"Significant after Holm-Bonferroni correction: {n_holm_sig}")

    if n_holm_sig:
        print("\nSurviving Holm-corrected significant results:")
        print(out[out["significant_holm_p<0.05"]][
            ["baseline", "client", "metric", "diff", "cohens_dz", "effect_size_label", "p_value_holm"]
        ].to_string(index=False))

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
