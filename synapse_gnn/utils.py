import os
import random

import numpy as np
import torch


def seed_everything(seed):
    """Same seed, same subgraph samples, same numbers: needed to compare runs fairly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_empty(folder):
    """Results are never overwritten: every run needs its own output folders."""
    if os.path.isdir(folder) and os.listdir(folder):
        raise FileExistsError(f"{folder} already has results. Point the config at a new folder.")
    os.makedirs(folder, exist_ok=True)
