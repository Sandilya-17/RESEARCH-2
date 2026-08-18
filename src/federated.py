import os
import sys
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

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


def local_train(model, train_loader, epochs, lr, weight_decay, device):
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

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
            loss_coarse = criterion(coarse_logits, coarse_labels)
            loss_fine = criterion(fine_logits, fine_labels)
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
    criterion = nn.CrossEntropyLoss()

    epoch_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        n_batches = 0
        for imgs, _fine_labels, coarse_labels in train_loader:
            imgs = imgs.to(device)
            coarse_labels = coarse_labels.to(device)

            optimizer.zero_grad()
            coarse_logits = model(imgs)
            loss = criterion(coarse_logits, coarse_labels)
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
    criterion = torch.nn.CrossEntropyLoss()

    global_params = {k: v.detach().clone().to(device) for k, v in global_state_dict.items()}

    epoch_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        n_batches = 0
        for images, fine_labels, coarse_labels in train_loader:
            images, coarse_labels = images.to(device), coarse_labels.to(device)
            optimizer.zero_grad()
            coarse_logits = model(images)
            loss = criterion(coarse_logits, coarse_labels)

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
        "coarse_f1_macro": f1_score(all_true, all_preds, average="macro", zero_division=0,
                                     labels=list(range(len(cfg.COARSE_CLASSES)))),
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
        "fine_f1_macro": f1_score(all_fine_true, all_fine_preds, average="macro", zero_division=0),
        "coarse_accuracy": accuracy_score(all_coarse_true, all_coarse_preds),
        "coarse_f1_macro": f1_score(all_coarse_true, all_coarse_preds, average="macro", zero_division=0,
                                     labels=list(range(len(cfg.COARSE_CLASSES)))),
    }
    return metrics, (all_fine_true, all_fine_preds, all_coarse_true, all_coarse_preds)
