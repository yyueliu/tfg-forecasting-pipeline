import numpy as np
import pandas as pd

def make_windows(series: pd.Series, window_size: int, horizon: int = 1):
    """
    Convert a time series into input-output windows for supervised learning
    
    X contains the past 'window_size' observations
    y contains the value 'horizon' steps ahead
    """
    # Convert the series to Numpy array for faster processing
    values = series.to_numpy(dtype=float)

    n = len(values)

    # Number of training samples that can be generated
    n_samples = n - window_size - horizon + 1

    # If the series is too short, return empty arrays
    if n_samples <= 0:
        return np.empty((0, window_size), dtype=float), np.empty((0,), dtype=float)
    
    # Matrix of input windows
    X = np.zeros((n_samples, window_size), dtype=float)

    # Target values
    y = np.zeros((n_samples,), dtype=float)

    # Create sliding windows over the time series
    for k in range(n_samples):
        # Past observations
        X[k] = values[k : k + window_size]

        # Future target value
        y[k] = values[k + window_size + horizon - 1]

    return X, y
