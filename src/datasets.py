import os
import sys
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class ChestXrayClientDataset(Dataset):
    def __init__(self, manifest_path, split, fine_classes, coarse_classes, train=False):
        df = pd.read_csv(manifest_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.fine_classes = fine_classes
        self.coarse_classes = coarse_classes
        self.fine_to_idx = {c: i for i, c in enumerate(fine_classes)}
        self.coarse_to_idx = {c: i for i, c in enumerate(coarse_classes)}
        self.transform = train_transform if train else eval_transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        img = self.transform(img)
        fine_idx = self.fine_to_idx[row["fine_label"]]
        coarse_idx = self.coarse_to_idx[row["coarse_label"]]
        return img, fine_idx, coarse_idx


def get_client_datasets(client):
    """client: one of cfg.CLIENTS, e.g. 'A1', 'A2', 'B1', 'B2'."""
    manifest = os.path.join(cfg.DATA_DIR, f"client_{client.lower()}_manifest.csv")
    fine_classes = cfg.CLIENT_FINE_CLASSES[client]

    train_ds = ChestXrayClientDataset(manifest, "train", fine_classes, cfg.COARSE_CLASSES, train=True)
    val_ds = ChestXrayClientDataset(manifest, "val", fine_classes, cfg.COARSE_CLASSES, train=False)
    test_ds = ChestXrayClientDataset(manifest, "test", fine_classes, cfg.COARSE_CLASSES, train=False)
    return train_ds, val_ds, test_ds
