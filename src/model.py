import torch
import torch.nn as nn
from torchvision import models


class Backbone(nn.Module):
    """Shared feature extractor. This + the coarse head get federated (aggregated)."""

    def __init__(self):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # drop final fc
        self.out_dim = resnet.fc.in_features  # 512

    def forward(self, x):
        x = self.features(x)
        return torch.flatten(x, 1)


class CoarseHead(nn.Module):
    """Shared global head predicting {Normal, Pneumonia, COVID}. Aggregated via FedAvg."""

    def __init__(self, in_dim, num_coarse_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_coarse_classes),
        )

    def forward(self, x):
        return self.fc(x)


class FineHead(nn.Module):
    """Client-specific head predicting the client's own local label set.
    Trained locally only -- NEVER aggregated. This is the personalization layer."""

    def __init__(self, in_dim, num_fine_classes):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_fine_classes),
        )

    def forward(self, x):
        return self.fc(x)


class FedMedModel(nn.Module):
    """Full model for one client: shared backbone + shared coarse head + local fine head."""

    def __init__(self, num_fine_classes, num_coarse_classes):
        super().__init__()
        self.backbone = Backbone()
        self.coarse_head = CoarseHead(self.backbone.out_dim, num_coarse_classes)
        self.fine_head = FineHead(self.backbone.out_dim, num_fine_classes)

    def forward(self, x):
        feats = self.backbone(x)
        coarse_logits = self.coarse_head(feats)
        fine_logits = self.fine_head(feats)
        return coarse_logits, fine_logits

    def federated_state_dict(self):
        """Only backbone + coarse_head params -- these are what get aggregated."""
        sd = {}
        sd.update({f"backbone.{k}": v for k, v in self.backbone.state_dict().items()})
        sd.update({f"coarse_head.{k}": v for k, v in self.coarse_head.state_dict().items()})
        return sd

    def load_federated_state_dict(self, sd):
        backbone_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        coarse_sd = {k[len("coarse_head."):]: v for k, v in sd.items() if k.startswith("coarse_head.")}
        self.backbone.load_state_dict(backbone_sd)
        self.coarse_head.load_state_dict(coarse_sd)


class PlainFedAvgModel(nn.Module):
    """Baseline 1: standard FedAvg, no personalization at all.
    Backbone + a SINGLE coarse head, both fully aggregated every round.
    Cannot predict fine-grained labels (clients don't share a fine label
    space), so this baseline is only evaluated on the coarse taxonomy --
    which is the fairest possible comparison point for plain FedAvg."""

    def __init__(self, num_coarse_classes):
        super().__init__()
        self.backbone = Backbone()
        self.coarse_head = CoarseHead(self.backbone.out_dim, num_coarse_classes)

    def forward(self, x):
        feats = self.backbone(x)
        return self.coarse_head(feats)

    def federated_state_dict(self):
        sd = {}
        sd.update({f"backbone.{k}": v for k, v in self.backbone.state_dict().items()})
        sd.update({f"coarse_head.{k}": v for k, v in self.coarse_head.state_dict().items()})
        return sd

    def load_federated_state_dict(self, sd):
        backbone_sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        coarse_sd = {k[len("coarse_head."):]: v for k, v in sd.items() if k.startswith("coarse_head.")}
        self.backbone.load_state_dict(backbone_sd)
        self.coarse_head.load_state_dict(coarse_sd)
