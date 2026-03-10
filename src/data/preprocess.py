import os
import json
import yaml
import numpy as np
from datetime import datetime

from src.data.load import load_ticker_csv
from src.features.windowing import make_windows

def load_config(path: str):
    """
    Load the YAML configuration file
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def temporal_split(X, y, train_ratio: float, val_ratio: float):
    """
    Split the dataset into train, validation and test sets while preserving time order
    """
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def main():
    cfg = load_config("config/config.yaml")

    raw_dir = cfg["paths"]["data_raw"]
    processed_dir = cfg["paths"]["data_processed"]
    os.makedirs(processed_dir, exist_ok=True)

    tickers = cfg["data"]["tickers"]
    field = cfg["data"]["price_field"]

    window_size = cfg["features"]["window_size"]
    horizon = cfg["features"]["horizon"]

    train_ratio = cfg["split"]["train_ratio"]
    val_ratio = cfg["split"]["val_ratio"]
    test_ratio = cfg["split"]["test_ratio"]
    
    # Check that split proportions sum to 1
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) >= 1e-9:
        raise ValueError("train_ratio, val_ratio and test_ratio must sum to 1.")

    min_dates, max_dates = [], []
    per_ticker_df = {}

    # Load all ticker data and collect date ranges
    for t in tickers:
        df = load_ticker_csv(raw_dir, t)
        per_ticker_df[t] = df
        min_dates.append(df["Date"].min())
        max_dates.append(df["Date"].max())

    # Compute the common overlapping date range
    common_start = max(min_dates)
    common_end = min(max_dates)

    for t in tickers:
        df = per_ticker_df[t]

        # Restrict each ticker to the common date range
        df = df[(df["Date"] >= common_start) & (df["Date"] <= common_end)].copy()

        if field not in df.columns:
            raise ValueError(f"{t}: field '{field}' not found in columns: {list(df.columns)}")
        
        # Extract the selected price series
        series = df[field].reset_index(drop=True)

        # Create input-output windows for forecasting
        X, y = make_windows(series, window_size=window_size, horizon=horizon)

        # Split the windows into train, validation and test sets
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = temporal_split(
            X, y, train_ratio=train_ratio, val_ratio=val_ratio
        )

        out_dir = os.path.join(processed_dir, t.replace("^", ""))
        os.makedirs(out_dir, exist_ok=True)

        # Save processed arrays
        np.save(os.path.join(out_dir, "X_train.npy"), X_train)
        np.save(os.path.join(out_dir, "y_train.npy"), y_train)
        np.save(os.path.join(out_dir, "X_val.npy"), X_val)
        np.save(os.path.join(out_dir, "y_val.npy"), y_val)
        np.save(os.path.join(out_dir, "X_test.npy"), X_test)
        np.save(os.path.join(out_dir, "y_test.npy"), y_test)

        # Save metadata for reproducibility
        meta = {
            "ticker": t,
            "field": field,
            "window_size": window_size,
            "horizon": horizon,
            "common_start": str(common_start.date()),
            "common_end": str(common_end.date()),
            "n_samples_total": int(len(X)),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"{t}: saved processed arrays to {out_dir} | total={len(X)}")

    print("\nDone.")

if __name__ == "__main__":
    main()