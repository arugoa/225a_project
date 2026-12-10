"""Config loading, seeding, device and naming helpers shared by train.py and main.py."""

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path="configs/default.yaml"):
    with open(ROOT / path if not Path(path).is_absolute() else path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def slug(name):
    return name.replace("/", "__").replace(" ", "_")


def run_tag(holdout):
    """'full' for the all-classes model, 'holdout_<class>' for the OOD experiment."""
    return "full" if holdout is None else f"holdout_{slug(holdout)}"
