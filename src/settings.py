"""Shared paths, labels, seeds, and paper fine-tuning constants."""

import random
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_XLSX = DATA_DIR / "tweets.xlsx"
TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV = DATA_DIR / "val.csv"
TEST_CSV = DATA_DIR / "test.csv"

CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

MODEL_NAME = "UBC-NLP/MARBERT"

LABELS = ["Negative", "Neutral", "Positive"]
LABEL_TO_ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID_TO_LABEL = {0: "Negative", 1: "Neutral", 2: "Positive"}

SPLIT_SEED = 42
TRAIN_SEEDS = [42, 43, 44]

# Paper fine-tuning settings (Abdul-Mageed et al., 2021, Section 3.4)
MAX_LENGTH = 256
BATCH_SIZE = 32
LEARNING_RATE = 2e-6
EPOCHS = 25


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
