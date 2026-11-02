"""
Central config for FedMedFusion.

Dataset locations come from environment variables so no machine-specific
paths live in the repo. Set them once before running data_prep.py:

    export COVID_DIR=/path/to/COVID-19_Radiography_Dataset
    export PNEUMONIA_DIR=/path/to/chest_xray

Download instructions are in README.md.
"""
import os

# ---------------------------------------------------------------------------
# DATASET PATHS (set via environment variables; see README.md)
# ---------------------------------------------------------------------------
COVID_DIR = os.environ.get("COVID_DIR", "")
PNEUMONIA_DIR = os.environ.get("PNEUMONIA_DIR", "")
# ---------------------------------------------------------------------------
# Project paths (relative to this file, shouldn't need to change)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "outputs")

for d in [DATA_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)


def experiment_dirs(experiment_name, seed):
    """Every experiment/seed combo gets its own isolated output folder."""
    base = os.path.join(OUTPUT_DIR, experiment_name, f"seed_{seed}")
    ckpt = os.path.join(base, "checkpoints")
    log = os.path.join(base, "logs")
    fig = os.path.join(base, "figures")
    for d in [base, ckpt, log, fig]:
        os.makedirs(d, exist_ok=True)
    return {"base": base, "checkpoints": ckpt, "logs": log, "figures": fig}


# ---------------------------------------------------------------------------
# Label taxonomies
# ---------------------------------------------------------------------------
DATASET_A_FINE_CLASSES = ["COVID", "Normal", "Lung_Opacity", "Viral Pneumonia"]
DATASET_B_FINE_CLASSES = ["NORMAL", "PNEUMONIA"]

COARSE_CLASSES = ["Normal", "Pneumonia", "COVID"]

DATASET_A_FINE_TO_COARSE = {
    "COVID": "COVID",
    "Normal": "Normal",
    "Lung_Opacity": "Pneumonia",
    "Viral Pneumonia": "Pneumonia",
}
DATASET_B_FINE_TO_COARSE = {
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
}

# ---------------------------------------------------------------------------
# Client topology: 4 clients total, 2 non-IID sub-clients per source dataset
# (client_a1, client_a2 come from COVID-19 Radiography; client_b1, client_b2
# come from Mooney Pneumonia). Each source dataset is split across its two
# sub-clients using a Dirichlet distribution over classes (alpha controls
# non-IID-ness: lower = more skewed / non-IID, higher = closer to IID).
# ---------------------------------------------------------------------------
CLIENTS = ["A1", "A2", "B1", "B2"]
CLIENT_SOURCE = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}
CLIENT_FINE_CLASSES = {
    "A1": DATASET_A_FINE_CLASSES, "A2": DATASET_A_FINE_CLASSES,
    "B1": DATASET_B_FINE_CLASSES, "B2": DATASET_B_FINE_CLASSES,
}
FINE_TO_COARSE = {
    "A1": DATASET_A_FINE_TO_COARSE, "A2": DATASET_A_FINE_TO_COARSE,
    "B1": DATASET_B_FINE_TO_COARSE, "B2": DATASET_B_FINE_TO_COARSE,
}
DIRICHLET_ALPHA = 0.5
# non-IID skew across the 2 sub-clients per dataset
USE_CLASS_WEIGHTS = True  # balanced CE weights from each client's train split

# ---------------------------------------------------------------------------
# Image / training hyperparameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2

NUM_ROUNDS = 15
FEDPROX_MU = 0.01
LOCAL_EPOCHS = 2
LR = 1e-4
WEIGHT_DECAY = 1e-5

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ---------------------------------------------------------------------------
# Multi-seed experiment runs (for mean +/- std reporting)
# ---------------------------------------------------------------------------
SEEDS = [42,123,2024,7,99]

# Kept for backward compatibility with any script referencing a single SEED
SEED = SEEDS[0]
