import random
import numpy as np

def set_global_seed(seed: int) -> None:
    """Set seeds for reproducibility (random, numpy, torch, xgboost...)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass