"""
BASELINE 1: Plain FedAvg, no personalization.
Every client trains the SAME single model (backbone + one coarse head),
fully aggregated every round. No fine heads, no personalization layers.
This is the standard textbook FedAvg approach applied naively to
label-heterogeneous clients -- evaluated on the coarse taxonomy only,
since that's the only label space plain FedAvg can support here.

Usage:
    python3 src/train_baseline_fedavg.py --seed 42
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

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg
from datasets import get_client_datasets
from model import PlainFedAvgModel
from federated import get_device, fedavg, local_train_single_head_fedprox, evaluate_single_head

EXPERIMENT_NAME = "baseline_fedprox"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(seed):
    set_seed(seed)
    dirs = cfg.experiment_dirs(EXPERIMENT_NAME, seed)
    device = get_device()
    print(f"[{EXPERIMENT_NAME} seed={seed}] Using device: {device}")

    train_loaders, val_loaders, models = {}, {}, {}
    for client in cfg.CLIENTS:
        train_ds, val_ds, _ = get_client_datasets(client)
        train_loaders[client] = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS)
        val_loaders[client] = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        models[client] = PlainFedAvgModel(len(cfg.COARSE_CLASSES))

    global_sd = models[cfg.CLIENTS[0]].federated_state_dict()
    for client in cfg.CLIENTS[1:]:
        models[client].load_federated_state_dict(global_sd)

    client_sizes = {c: len(train_loaders[c].dataset) for c in cfg.CLIENTS}
    log_rows = []

    for rnd in range(1, cfg.NUM_ROUNDS + 1):
        t0 = time.time()
        row = {"round": rnd}
        state_dicts, weights = [], []

        for client in cfg.CLIENTS:
            losses = local_train_single_head_fedprox(models[client], train_loaders[client], cfg.LOCAL_EPOCHS, cfg.LR, cfg.WEIGHT_DECAY, device, global_sd, mu=cfg.FEDPROX_MU)
            row[f"{client}_train_loss"] = losses[-1]
            sd = {k: v.cpu() for k, v in models[client].federated_state_dict().items()}
            state_dicts.append(sd)
            weights.append(client_sizes[client])

        global_sd = fedavg(state_dicts, weights)
        for client in cfg.CLIENTS:
            models[client].load_federated_state_dict(global_sd)

        for client in cfg.CLIENTS:
            metrics, _ = evaluate_single_head(models[client], val_loaders[client], device)
            row[f"{client}_val_coarse_acc"] = metrics["coarse_accuracy"]

        row["seconds"] = round(time.time() - t0, 1)
        log_rows.append(row)
        summary = " | ".join(f"{c}: coarse={row[f'{c}_val_coarse_acc']:.3f}" for c in cfg.CLIENTS)
        print(f"  Round {rnd}/{cfg.NUM_ROUNDS}: {summary} ({row['seconds']}s)")

        torch.save({"global_state": global_sd, "round": rnd}, os.path.join(dirs["checkpoints"], "latest.pt"))
        pd.DataFrame(log_rows).to_csv(os.path.join(dirs["logs"], "training_log.csv"), index=False)

    print(f"[{EXPERIMENT_NAME} seed={seed}] Done. Outputs in {dirs['base']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=cfg.SEEDS[0])
    args = parser.parse_args()
    main(args.seed)
