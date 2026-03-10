import numpy as np
from sklearn.linear_model import LinearRegression
from src.models.base import BaseModel

class LinearRegressionModel(BaseModel):
    """
    Linear regression model used as a simple baseline for forecasting
    """
    
    def __init__(self, **kwargs):
        # Initialize sklearn LinearRegression with optional parameters
        self.model = LinearRegression(**kwargs)

    def fit(self, X, y):
        # Train the regression model
        self.model.fit(X, y)
        return self
    
    def predict(self, X):
        X = np.asarray(X)

        # Predict the target values
        return self.model.predict(X)
    