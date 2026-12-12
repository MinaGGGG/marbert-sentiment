"""Small helpers shared by every script: seeding, config loading, JSON I/O."""
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import yaml

# PyYAML reads "2e-5" as a *string* (it wants "2.0e-5"), so we convert those ourselves.
_SCIENTIFIC = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+$")


def set_seed(seed: int) -> None:
    """Fix every random number generator we use (python, numpy, torch CPU + GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _coerce(value):
    if isinstance(value, str) and _SCIENTIFIC.match(value):
        return float(value)
    return value


def load_config(path, overrides=None) -> dict:
    """Read a YAML config.

    * A config may start from another one with `base: other.yaml` (path relative to
      the config file). Variant configs then only list what they CHANGE.
    * `overrides` is a list like ["epochs=2", "lr=2e-5"] (command line --set).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = cfg.pop("base", None)
    if base:
        merged = load_config(path.parent / base)
        merged.update(cfg)
        cfg = merged
    cfg = {k: _coerce(v) for k, v in cfg.items()}
    for item in overrides or []:
        key, value = item.split("=", 1)
        cfg[key] = _coerce(yaml.safe_load(value))
    return cfg


def save_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
