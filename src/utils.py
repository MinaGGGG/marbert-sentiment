"""Shared constants, reproducibility helpers, and light Arabic preprocessing."""

import os
import random
import re

import numpy as np
import torch

LABEL2ID = {"Negative": 0, "Neutral": 1, "Positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
CLASS_NAMES = ["Negative", "Neutral", "Positive"]

DEFAULT_SEED = 42
MULTI_SEEDS = [42, 123, 2024]

# Regex patterns for MARBERT Section 3.1.2 light preprocessing
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_USER_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\S+)")
_WHITESPACE_RE = re.compile(r"\s+")


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fix all relevant random seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_arabic_text(text: str) -> str:
    """Apply the paper's light pre-processing

    - Remove Arabic diacritics
    - Replace URLs, user mentions, and hashtags with generic tokens URL, USER, HASHTAG
    - Collapse extra whitespace
    """
    if not isinstance(text, str):
        text = str(text)
    text = _DIACRITICS_RE.sub("", text)
    text = _URL_RE.sub(" URL ", text)
    text = _USER_RE.sub(" USER ", text)
    text = _HASHTAG_RE.sub(" HASHTAG ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text
