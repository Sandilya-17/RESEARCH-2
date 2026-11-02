"""
1. Scans both source datasets (COVID-19 Radiography, Mooney Pneumonia).
2. Splits EACH source dataset across 2 non-IID sub-clients using a
   Dirichlet(alpha) distribution over classes -- this simulates 2 hospitals
   per disease type with different class mixes (realistic non-IID FL setup),
   giving 4 clients total: A1, A2, B1, B2.
3. Builds per-client manifest CSVs with train/val/test splits.
4. Saves audit TABLE (class balance per client) + BAR CHART.

Data partitioning uses a FIXED seed (independent of the multi-seed training
runs) so every experiment/seed in run_all_experiments.py trains and evaluates
on the exact same client data -- only model init / optimization stochasticity
varies across seeds, which is what you want for a fair mean +/- std comparison.
"""
import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

PARTITION_SEED = 42  # fixed, independent of cfg.SEEDS (training-run seeds)
rng = np.random.default_rng(PARTITION_SEED)


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def scan_dataset_a():
    rows = []
    for cls in cfg.DATASET_A_FINE_CLASSES:
        class_dir = os.path.join(cfg.COVID_DIR, cls, "images")
        if not os.path.isdir(class_dir):
            class_dir = os.path.join(cfg.COVID_DIR, cls)
        if not os.path.isdir(class_dir):
            print(f"[WARN] Dataset A: folder not found for class '{cls}': {class_dir}")
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                rows.append({"filepath": os.path.join(class_dir, fname), "fine_label": cls})
    return pd.DataFrame(rows)


def scan_dataset_b():
    rows = []
    for split in ["train", "val", "test"]:
        for cls in cfg.DATASET_B_FINE_CLASSES:
            class_dir = os.path.join(cfg.PNEUMONIA_DIR, split, cls)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    rows.append({"filepath": os.path.join(class_dir, fname), "fine_label": cls})
    return pd.DataFrame(rows)


def dirichlet_split_two_clients(df, fine_classes, alpha):
    """Split df into 2 sub-clients per class using Dirichlet(alpha) proportions.
    Low alpha => one sub-client gets most of a class (non-IID); high alpha => ~even split."""
    assignment = np.empty(len(df), dtype=int)
    for cls in fine_classes:
        idx = df.index[df["fine_label"] == cls].to_numpy().copy()
        rng.shuffle(idx)
        if len(idx) == 0:
            continue
        proportions = rng.dirichlet([alpha, alpha])
        proportions[0] = np.clip(proportions[0], 0.15, 0.85)
        split_point = int(round(proportions[0] * len(idx)))
        split_point = min(max(split_point, 1), len(idx) - 1) if len(idx) > 1 else len(idx)
        assignment[df.index.get_indexer(idx[:split_point])] = 0
        assignment[df.index.get_indexer(idx[split_point:])] = 1
    df = df.copy()
    df["sub_client"] = assignment
    return df[df["sub_client"] == 0].drop(columns="sub_client"), df[df["sub_client"] == 1].drop(columns="sub_client")


def add_splits(df):
    df = df.sample(frac=1, random_state=PARTITION_SEED).reset_index(drop=True)
    n = len(df)
    n_train = int(n * cfg.TRAIN_RATIO)
    n_val = int(n * cfg.VAL_RATIO)
    df["split"] = "test"
    df.loc[:n_train, "split"] = "train"
    df.loc[n_train:n_train + n_val, "split"] = "val"
    return df


def main():
    print("Scanning Dataset A (COVID-19 Radiography Database)...")
    df_a = scan_dataset_a()
    print(f"  found {len(df_a)} images")

    print("Scanning Dataset B (Mooney Pneumonia)...")
    df_b = scan_dataset_b()
    print(f"  found {len(df_b)} images")

    if len(df_a) == 0 or len(df_b) == 0:
        print("[ERROR] One of the datasets returned 0 images. Set COVID_DIR and PNEUMONIA_DIR (see README.md).")
        sys.exit(1)

    print("Spot-checking a sample of images for corruption...")
    for df, name in [(df_a, "A"), (df_b, "B")]:
        sample = df.sample(min(50, len(df)), random_state=PARTITION_SEED)
        bad = [p for p in sample["filepath"] if not is_valid_image(p)]
        print(f"  Dataset {name}: {'OK' if not bad else f'{len(bad)} corrupt files!'}")

    print(f"\nSplitting each dataset into 2 non-IID sub-clients (Dirichlet alpha={cfg.DIRICHLET_ALPHA})...")
    df_a1, df_a2 = dirichlet_split_two_clients(df_a, cfg.DATASET_A_FINE_CLASSES, cfg.DIRICHLET_ALPHA)
    df_b1, df_b2 = dirichlet_split_two_clients(df_b, cfg.DATASET_B_FINE_CLASSES, cfg.DIRICHLET_ALPHA)

    client_dfs = {"A1": df_a1, "A2": df_a2, "B1": df_b1, "B2": df_b2}
    audit_rows = []

    for client, df in client_dfs.items():
        df = df.copy()
        source = cfg.CLIENT_SOURCE[client]
        fine_to_coarse = cfg.FINE_TO_COARSE[client]
        df["coarse_label"] = df["fine_label"].map(fine_to_coarse)
        df = add_splits(df)
        out_path = os.path.join(cfg.DATA_DIR, f"client_{client.lower()}_manifest.csv")
        df.to_csv(out_path, index=False)
        print(f"Client {client} ({len(df)} images) -> {out_path}")

        counts = df.groupby("fine_label").size().reset_index(name="count")
        counts["client"] = client
        audit_rows.append(counts)

    audit_table = pd.concat(audit_rows, ignore_index=True)
    audit_path = os.path.join(cfg.OUTPUT_DIR, "data_audit.csv")
    audit_table.to_csv(audit_path, index=False)
    print(f"\nClass balance table saved to {audit_path}")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, client in zip(axes.flat, cfg.CLIENTS):
        vc = client_dfs[client]["fine_label"].value_counts()
        ax.bar(vc.index, vc.values, color="#4C72B0")
        ax.set_title(f"Client {client} ({cfg.CLIENT_SOURCE[client]}-source)")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    fig_path = os.path.join(cfg.OUTPUT_DIR, "class_balance_4clients.png")
    plt.savefig(fig_path, dpi=150)
    print(f"Class balance chart saved to {fig_path}")

    print("\nDone. Next: python3 src/run_all_experiments.py")


if __name__ == "__main__":
    main()
