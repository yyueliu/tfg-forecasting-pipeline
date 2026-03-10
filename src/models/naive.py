import numpy as np
from src.models.base import BaseModel

class NaiveLastValue(BaseModel):
    """
    Naive forecasting baseline: predicts the last observed value 
    in the input window
    """
    
    def fit(self, X, y):
        # No training is needed for the naive model
        return self
    
    def predict(self, X):
        X = np.asarray(X)
        
        # Return the last value of each input window
        return X[:, -1]