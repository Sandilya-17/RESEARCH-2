import os
import sys
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fedavg(state_dicts, weights):
    """Weighted average of a list of federated_state_dict()s.
    weights: list of floats (e.g. client dataset sizes), gets normalized."""
    total = sum(weights)
    norm_weights = [w / total for w in weights]

    avg_sd = copy.deepcopy(state_dicts[0])
    for key in avg_sd.keys():
        avg_sd[key] = avg_sd[key].float() * norm_weights[0]
        for sd, w in zip(state_dicts[1:], norm_weights[1:]):
            avg_sd[key] += sd[key].float() * w
    return avg_sd


# ---------------------------------------------------------------------------
# Class weighting (Step 2)
# ---------------------------------------------------------------------------
def class_weights_from_labels(labels, num_classes):
    """Balanced class weights w_c = N / (K * n_c), computed over the classes
    that actually occur in this client's TRAINING labels (K = number present).
    Classes absent from the client get weight 1.0; they never appear as
    targets for that client, so the value has no effect on the loss."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    present = counts > 0
    n_present = int(present.sum())
    total = counts.sum()
    w = np.ones(num_classes, dtype=np.float32)
    if n_present > 0:
        w[present] = total / (n_present * counts[present])
    return torch.tensor(w, dtype=torch.float32)


def make_loss_fns(train_loader, device):
    """Return (fine_criterion, coarse_criterion) for this client's training set.
    Weights come from the client's own training split, so they're computed
    locally and never shared. Set cfg.USE_CLASS_WEIGHTS = False to disable."""
    ds = train_loader.dataset
    if not getattr(cfg, "USE_CLASS_WEIGHTS", False):
        return nn.CrossEntropyLoss(), nn.CrossEntropyLoss()

    coarse_idx = ds.df["coarse_label"].map(ds.coarse_to_idx).values
    coarse_w = class_weights_from_labels(coarse_idx, len(ds.coarse_classes)).to(device)
    fine_loss = nn.CrossEntropyLoss()  # placeholder, replaced below if fine head exists
    if "fine_label" in ds.df.columns:
        fine_idx = ds.df["fine_label"].map(ds.fine_to_idx).values
        fine_w = class_weights_from_labels(fine_idx, len(ds.fine_classes)).to(device)
        fine_loss = nn.CrossEntropyLoss(weight=fine_w)
    return fine_loss, nn.CrossEntropyLoss(weight=coarse_w)


def local_train(model, train_loader, epochs, lr, weight_decay, device):
    """Two-head training (main method and local-only baseline)."""
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    fine_criterion, coarse_criterion = make_loss_fns(train_loader, device)

    epoch_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        n_batches = 0
        for imgs, fine_labels, coarse_labels in train_loader:
            imgs = imgs.to(device)
            fine_labels = fine_labels.to(device)
            coarse_labels = coarse_labels.to(device)

            optimizer.zero_grad()
            coarse_logits, fine_logits = model(imgs)
            loss_coarse = coarse_criterion(coarse_logits, coarse_labels)
            loss_fine = fine_criterion(fine_logits, fine_labels)
            loss = loss_coarse + loss_fine
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
        epoch_losses.append(running_loss / max(n_batches, 1))
    return epoch_losses


def local_train_single_head(model, train_loader, epochs, lr, weight_decay, device):
    """For PlainFedAvgModel baseline: single coarse-only output, single loss."""
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    _, coarse_criterion = make_loss_fns(train_loader, device)

    epoch_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        n_batches = 0
        for imgs, _fine_labels, coarse_labels in train_loader:
            imgs = imgs.to(device)
            coarse_labels = coarse_labels.to(device)

            optimizer.zero_grad()
            coarse_logits = model(imgs)
            loss = coarse_criterion(coarse_logits, coarse_labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
        epoch_losses.append(running_loss / max(n_batches, 1))
    return epoch_losses


def local_train_single_head_fedprox(model, train_loader, epochs, lr, weight_decay, device, global_state_dict, mu=0.01):
    """For PlainFedAvgModel baseline with FedProx proximal term added to the loss."""
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    _, coarse_criterion = make_loss_fns(train_loader, device)

    global_params = {k: v.detach().clone().to(device) for k, v in global_state_dict.items()}

    epoch_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        n_batches = 0
        for images, _fine_labels, coarse_labels in train_loader:
            images, coarse_labels = images.to(device), coarse_labels.to(device)
            optimizer.zero_grad()
            coarse_logits = model(images)
            loss = coarse_criterion(coarse_logits, coarse_labels)

            prox_term = 0.0
            for name, param in model.named_parameters():
                if name in global_params:
                    prox_term = prox_term + ((param - global_params[name]) ** 2).sum()
            loss = loss + (mu / 2.0) * prox_term

            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        epoch_losses.append(running_loss / max(n_batches, 1))
    return epoch_losses


# ---------------------------------------------------------------------------
# Metrics (Step 3)
# ---------------------------------------------------------------------------
def macro_f1(y_true, y_pred):
    """Macro-F1 over the labels that appear in y_true OR y_pred (sklearn's default).
    Previously the coarse metric forced all 3 coarse classes into the average,
    so B clients (which have no COVID images) were capped near 0.63. Labels a
    client never sees and never predicts are now excluded instead of counted as 0."""
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


@torch.no_grad()
def evaluate_single_head(model, loader, device):
    model.to(device)
    model.eval()
    all_preds, all_true = [], []
    for imgs, _fine_labels, coarse_labels in loader:
        imgs = imgs.to(device)
        coarse_logits = model(imgs)
        preds = coarse_logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_true.extend(coarse_labels.numpy())
    metrics = {
        "coarse_accuracy": accuracy_score(all_true, all_preds),
        "coarse_balanced_accuracy": balanced_accuracy_score(all_true, all_preds),
        "coarse_f1_macro": macro_f1(all_true, all_preds),
    }
    return metrics, (all_true, all_preds)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.to(device)
    model.eval()
    all_fine_preds, all_fine_true = [], []
    all_coarse_preds, all_coarse_true = [], []

    for imgs, fine_labels, coarse_labels in loader:
        imgs = imgs.to(device)
        coarse_logits, fine_logits = model(imgs)
        fine_preds = fine_logits.argmax(dim=1).cpu().numpy()
        coarse_preds = coarse_logits.argmax(dim=1).cpu().numpy()

        all_fine_preds.extend(fine_preds)
        all_fine_true.extend(fine_labels.numpy())
        all_coarse_preds.extend(coarse_preds)
        all_coarse_true.extend(coarse_labels.numpy())

    metrics = {
        "fine_accuracy": accuracy_score(all_fine_true, all_fine_preds),
        "fine_balanced_accuracy": balanced_accuracy_score(all_fine_true, all_fine_preds),
        "fine_f1_macro": macro_f1(all_fine_true, all_fine_preds),
        "coarse_accuracy": accuracy_score(all_coarse_true, all_coarse_preds),
        "coarse_balanced_accuracy": balanced_accuracy_score(all_coarse_true, all_coarse_preds),
        "coarse_f1_macro": macro_f1(all_coarse_true, all_coarse_preds),
    }
    return metrics, (all_fine_true, all_fine_preds, all_coarse_true, all_coarse_preds)
