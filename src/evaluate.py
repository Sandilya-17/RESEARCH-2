"""
Test-set evaluation for any of the 3 experiments (main_hierarchical,
baseline_fedavg_plain, baseline_local_only) at a given seed. Saves a
per-client test-metrics table into that experiment/seed's logs folder.

Usage:
    python3 src/evaluate.py --experiment main_hierarchical --seed 42
    python3 src/evaluate.py --experiment baseline_fedavg_plain --seed 42
    python3 src/evaluate.py --experiment baseline_local_only --seed 42
"""
import os
import sys
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg
from datasets import get_client_datasets
from model import FedMedModel, PlainFedAvgModel
from federated import get_device, evaluate_model, evaluate_single_head


def save_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False)
    ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def eval_main_hierarchical(seed, dirs, device):
    ckpt = torch.load(os.path.join(dirs["checkpoints"], "latest.pt"), map_location=device)
    rows = []
    for client in cfg.CLIENTS:
        _, _, test_ds = get_client_datasets(client)
        test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        model = FedMedModel(len(cfg.CLIENT_FINE_CLASSES[client]), len(cfg.COARSE_CLASSES))
        model.load_federated_state_dict(ckpt["global_backbone_coarse"])
        model.fine_head.load_state_dict(ckpt[f"{client}_fine_head"])
        model.to(device)

        metrics, (fine_true, fine_pred, coarse_true, coarse_pred) = evaluate_model(model, test_loader, device)
        rows.append({"client": client, "seed": seed, **metrics})

        save_confusion_matrix(coarse_true, coarse_pred, cfg.COARSE_CLASSES,
                               f"{client} coarse (seed {seed})",
                               os.path.join(dirs["figures"], f"confusion_coarse_{client}.png"))
    return pd.DataFrame(rows)


def eval_baseline_fedavg(seed, dirs, device):
    ckpt = torch.load(os.path.join(dirs["checkpoints"], "latest.pt"), map_location=device)
    rows = []
    for client in cfg.CLIENTS:
        _, _, test_ds = get_client_datasets(client)
        test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        model = PlainFedAvgModel(len(cfg.COARSE_CLASSES))
        model.load_federated_state_dict(ckpt["global_state"])
        model.to(device)

        metrics, (coarse_true, coarse_pred) = evaluate_single_head(model, test_loader, device)
        rows.append({"client": client, "seed": seed, **metrics})

        save_confusion_matrix(coarse_true, coarse_pred, cfg.COARSE_CLASSES,
                               f"{client} coarse [FedAvg baseline] (seed {seed})",
                               os.path.join(dirs["figures"], f"confusion_coarse_{client}.png"))
    return pd.DataFrame(rows)


def eval_baseline_local(seed, dirs, device):
    rows = []
    for client in cfg.CLIENTS:
        _, _, test_ds = get_client_datasets(client)
        test_loader = DataLoader(test_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        model = FedMedModel(len(cfg.CLIENT_FINE_CLASSES[client]), len(cfg.COARSE_CLASSES))
        ckpt = torch.load(os.path.join(dirs["checkpoints"], f"{client}_latest.pt"), map_location=device)
        model.load_federated_state_dict(ckpt["backbone_coarse"])
        model.fine_head.load_state_dict(ckpt["fine_head"])
        model.to(device)

        metrics, (fine_true, fine_pred, coarse_true, coarse_pred) = evaluate_model(model, test_loader, device)
        rows.append({"client": client, "seed": seed, **metrics})

        save_confusion_matrix(coarse_true, coarse_pred, cfg.COARSE_CLASSES,
                               f"{client} coarse [Local-only baseline] (seed {seed})",
                               os.path.join(dirs["figures"], f"confusion_coarse_{client}.png"))
    return pd.DataFrame(rows)


EVALUATORS = {
    "main_hierarchical": eval_main_hierarchical,
    
"baseline_fedprox": eval_baseline_fedavg,
"baseline_fedavg_plain": eval_baseline_fedavg,
    "baseline_local_only": eval_baseline_local,
}


def main(experiment, seed):
    device = get_device()
    dirs = cfg.experiment_dirs(experiment, seed)
    print(f"Evaluating {experiment} (seed={seed}) on device {device}...")

    df = EVALUATORS[experiment](seed, dirs, device)
    out_path = os.path.join(dirs["logs"], "test_metrics.csv")
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=list(EVALUATORS.keys()))
    parser.add_argument("--seed", type=int, default=cfg.SEEDS[0])
    args = parser.parse_args()
    main(args.experiment, args.seed)
