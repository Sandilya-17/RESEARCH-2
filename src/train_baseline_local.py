"""
BASELINE 2: Local-only training, NO federation at all.
Each client trains its own FedMedModel completely independently -- no
weight sharing, no aggregation, no communication rounds. This is the lower
bound: if your federated method doesn't beat this, federation isn't helping.
Each client still gets the same total number of local epochs as the
federated runs (LOCAL_EPOCHS * NUM_ROUNDS) so training compute is matched.

Usage:
    python3 src/train_baseline_local.py --seed 42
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
from model import FedMedModel
from federated import get_device, local_train, evaluate_model

EXPERIMENT_NAME = "baseline_local_only"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(seed):
    set_seed(seed)
    dirs = cfg.experiment_dirs(EXPERIMENT_NAME, seed)
    device = get_device()
    print(f"[{EXPERIMENT_NAME} seed={seed}] Using device: {device}")

    total_local_epochs = cfg.LOCAL_EPOCHS * cfg.NUM_ROUNDS  # match total compute to federated runs
    log_rows = []

    for client in cfg.CLIENTS:
        train_ds, val_ds, _ = get_client_datasets(client)
        train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=cfg.NUM_WORKERS)
        val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=cfg.NUM_WORKERS)
        model = FedMedModel(len(cfg.CLIENT_FINE_CLASSES[client]), len(cfg.COARSE_CLASSES))

        print(f"  Training Client {client} independently ({total_local_epochs} epochs, no aggregation)...")
        t0 = time.time()
        # train in chunks so we can log intermediate progress comparable to federated rounds
        chunk = cfg.LOCAL_EPOCHS
        for rnd in range(1, cfg.NUM_ROUNDS + 1):
            local_train(model, train_loader, chunk, cfg.LR, cfg.WEIGHT_DECAY, device)
            metrics, _ = evaluate_model(model, val_loader, device)
            log_rows.append({
                "client": client, "round": rnd,
                "val_fine_acc": metrics["fine_accuracy"],
                "val_coarse_acc": metrics["coarse_accuracy"],
            })
        elapsed = time.time() - t0
        final = log_rows[-1]
        print(f"    Client {client} final: fine_acc={final['val_fine_acc']:.3f} coarse_acc={final['val_coarse_acc']:.3f} ({elapsed:.1f}s)")

        torch.save({
            "backbone_coarse": model.federated_state_dict(),
            "fine_head": model.fine_head.state_dict(),
        }, os.path.join(dirs["checkpoints"], f"{client}_latest.pt"))

    pd.DataFrame(log_rows).to_csv(os.path.join(dirs["logs"], "training_log.csv"), index=False)
    print(f"[{EXPERIMENT_NAME} seed={seed}] Done. Outputs in {dirs['base']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=cfg.SEEDS[0])
    args = parser.parse_args()
    main(args.seed)
