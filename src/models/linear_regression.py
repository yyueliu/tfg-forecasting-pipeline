import os
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from src.models.base import BaseModel

class LinearRegressionModel(BaseModel):
    """
    Linear regression model used as a simple baseline for forecasting
    """
    
    def __init__(self, **kwargs):
        # Initialize sklearn LinearRegression with optional parameters
        self.model = LinearRegression(**kwargs)

    def fit(self, X, y, X_val=None, y_val=None):
        # Train the regression model
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        X = np.asarray(X)

        # Predict the target values
        return self.model.predict(X)
    
    def save(self, path: str):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        joblib.dump(self.model, path)

    @classmethod
    def load(cls, path: str):
        instance = cls()
        instance.model = joblib.load(path)
        return instance  