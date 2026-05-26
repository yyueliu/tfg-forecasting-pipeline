import numpy as np

def rmse(y_true, y_pred):
    """
    Root Mean Squared Error (RMSE)
    Penalizes large errors more strongly due to squared term
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):
    """
    Mean Absolute Error (MAE)
    Measures the average absolute difference between predictions and true values
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def mape(y_true, y_pred, eps=1e-8):
    """
    Mean Absolute Percentage Error (MAPE)
    Uses a small epsilon to avoid division to zero
    Must be called with price-space values, not first-difference values
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if np.mean(np.abs(y_true)) < 1.0:
        raise ValueError(
            f"mape() received y_true with mean absolute value "
            f"{np.mean(np.abs(y_true)):.6} < 1.0. MAPE must be evaluated in "
            f"price space (pass y_test_price, not y_test). Near-zero denominators "
            f"produce meaningless results."
        )
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def directional_accuracy(y_true, y_pred):
    """
    Directional Accuracy (DA)
    Percentage of test samples where the predicted direction of price change matches the actual direction.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(y_true[mask]) == np.sign(y_pred[mask])) * 100.0)

METRIC_REGISTRY = {
    "rmse": rmse,
    "mae": mae,
    "mape": mape,
    "directional_accuracy": directional_accuracy,
}

# Metrics that must be evaluated in diff space (y_test, y_pred_diff)
DIFF_SPACE_METRICS = frozenset({"directional_accuracy"})