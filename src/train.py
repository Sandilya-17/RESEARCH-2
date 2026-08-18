"""
MAIN METHOD: Federated hierarchical multi-task learning across 4 non-IID
clients (A1, A2 from COVID-19 Radiography; B1, B2 from Mooney Pneumonia).
Shared backbone + shared coarse head aggregated via FedAvg every round;
personalized fine heads trained locally only, never aggregated.

Usage:
    python3 src/train.py --seed 42
"""
import os
import sys
import time
import argparse
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg
from datasets import get_client_datasets
from model import FedMedModel
from federated import get_device, fedavg, local_train, evaluate_model

EXPERIMENT_NAME = "main_hierarchical"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(seed):
    set_seed(seed)
    dirs = cfg.experiment_dirs(EXPERIMENT_NAME, seed)
    device = get_device()
    print(f"[{EXPERIMENT_NAME} seed={seed}] Using device: {device}")

    train_sets, val_loaders, models = {}, {}, {}
    for client in cfg.CLIENTS:
        train_ds, val_ds, test_ds = get_client_datasets(client)
        train_sets[client] = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS)
        val_loaders[client] = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        models[client] = FedMedModel(len(cfg.CLIENT_FINE_CLASSES[client]), len(cfg.COARSE_CLASSES))
        print(f"  Client {client}: {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test")

    # sync all clients to the same initial backbone+coarse head
    global_sd = models[cfg.CLIENTS[0]].federated_state_dict()
    for client in cfg.CLIENTS[1:]:
        models[client].load_federated_state_dict(global_sd)

    client_sizes = {c: len(train_sets[c].dataset) for c in cfg.CLIENTS}
    log_rows = []

    for rnd in range(1, cfg.NUM_ROUNDS + 1):
        t0 = time.time()
        row = {"round": rnd}
        state_dicts, weights = [], []

        for client in cfg.CLIENTS:
            losses = local_train(models[client], train_sets[client], cfg.LOCAL_EPOCHS, cfg.LR, cfg.WEIGHT_DECAY, device)
            row[f"{client}_train_loss"] = losses[-1]
            sd = {k: v.cpu() for k, v in models[client].federated_state_dict().items()}
            state_dicts.append(sd)
            weights.append(client_sizes[client])

        global_sd = fedavg(state_dicts, weights)
        for client in cfg.CLIENTS:
            models[client].load_federated_state_dict(global_sd)

        for client in cfg.CLIENTS:
            metrics, _ = evaluate_model(models[client], val_loaders[client], device)
            row[f"{client}_val_fine_acc"] = metrics["fine_accuracy"]
            row[f"{client}_val_coarse_acc"] = metrics["coarse_accuracy"]

        row["seconds"] = round(time.time() - t0, 1)
        log_rows.append(row)
        summary = " | ".join(f"{c}: fine={row[f'{c}_val_fine_acc']:.3f} coarse={row[f'{c}_val_coarse_acc']:.3f}" for c in cfg.CLIENTS)
        print(f"  Round {rnd}/{cfg.NUM_ROUNDS}: {summary} ({row['seconds']}s)")

        ckpt = {"global_backbone_coarse": global_sd, "round": rnd}
        for client in cfg.CLIENTS:
            ckpt[f"{client}_fine_head"] = models[client].fine_head.state_dict()
        torch.save(ckpt, os.path.join(dirs["checkpoints"], "latest.pt"))

        pd.DataFrame(log_rows).to_csv(os.path.join(dirs["logs"], "training_log.csv"), index=False)

    log_df = pd.DataFrame(log_rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    for client in cfg.CLIENTS:
        ax.plot(log_df["round"], log_df[f"{client}_val_coarse_acc"], label=f"{client} (coarse)")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Validation coarse accuracy")
    ax.set_title(f"{EXPERIMENT_NAME} (seed={seed})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(dirs["figures"], "training_curves.png"), dpi=150)

    print(f"[{EXPERIMENT_NAME} seed={seed}] Done. Outputs in {dirs['base']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=cfg.SEEDS[0])
    args = parser.parse_args()
    main(args.seed)
