import random
import numpy as np

def set_global_seed(seed: int) -> None:
    """
    Set seeds for reproducibility (random, NumPy, PyTorch, cuDNN).
    
    XGBoost determinism is not handled here. It is achieved by passing random_state=seed
    and n_jobs = 1 directly to XGBRegressor at construction time in src/models/xgboost.py
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass