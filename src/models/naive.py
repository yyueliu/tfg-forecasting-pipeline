import os
import json
import numpy as np
from src.models.base import BaseModel

class NaiveDriftZero(BaseModel):
    """
    Predicts zero price change every step (random walk, no drift).
    """
    
    def fit(self, X, y, X_val=None, y_val=None):
        # No training is needed for the naive model
        return self
    
    def predict(self, X):
        # predict zero diff; reconstructed price equals previous price
        return np.zeros(len(X))
    
    def save(self, path: str):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"model": "NaiveDriftZero"}, f)
    
    @classmethod
    def load(cls, path: str):
        return cls()