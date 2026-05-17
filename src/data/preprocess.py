import os
import json
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

from src.data.load import load_ticker_csv
from src.features.windowing import make_windows
from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed
from sklearn.preprocessing import StandardScaler, MinMaxScaler

SCALER_MAP = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
}

def main():
    cfg = load_config("config/config.yaml")
    set_global_seed(cfg["project"]["seed"])

    raw_dir = cfg["paths"]["data_raw"]
    processed_dir = cfg["paths"]["data_processed"]
    os.makedirs(processed_dir, exist_ok=True)

    tickers = cfg["data"]["tickers"]
    field = cfg["data"]["price_field"]

    window_size = cfg["features"]["window_size"]
    horizon = cfg["features"]["horizon"]

    target_type = cfg["target"]["type"]
    assert target_type == "diff", (
        f"target.type='{target_type}' is not supported. Only 'diff' is supported."
    )
    if horizon != 1:
        raise ValueError(
            f"horizon={horizon} is not supported. "
            "The diff target stores a single price change per sample. "
            "Reconstruction the absolute price for horizon > 1 requires summing "
            "intermediate differences, which is not implemented. "
            "Set features.horizon to 1."
    )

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

    preprocess_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for t in tickers:
        df = per_ticker_df[t]

        # Restrict each ticker to the common date range
        df = df[(df["Date"] >= common_start) & (df["Date"] <= common_end)].copy()

        if field not in df.columns:
            raise ValueError(f"{t}: field '{field}' not found in columns: {list(df.columns)}")
        
        # Extract the selected price series
        series = df[field].reset_index(drop=True)
        price_values = series.to_numpy(dtype=float)

        # window over daily differences, not raw prices
        window_input = pd.Series(np.diff(price_values))

        # Create input-output windows for forecasting
        X, y = make_windows(window_input, window_size=window_size, horizon=horizon)
        n = len(X)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        X_train = X[:n_train]
        y_train = y[:n_train]
        X_val = X[n_train:n_train + n_val]
        y_val = y[n_train:n_train + n_val]
        X_test = X[n_train + n_val:]
        y_test = y[n_train + n_val:]

        # anchor[k] is the last price in the k-th input window
        anchor = price_values[window_size : window_size + n]
        P_anchor_train = anchor[:n_train]
        P_anchor_val = anchor[n_train:n_train + n_val]
        P_anchor_test = anchor[n_train + n_val:]
        y_test_price = P_anchor_test + y_test


        out_dir = os.path.join(processed_dir, t.replace("^", ""))
        os.makedirs(out_dir, exist_ok=True)

        scale = cfg["preprocessing"]["scale"]
        if scale:
            scaler_name = cfg["preprocessing"]["scaler"]
            if scaler_name not in SCALER_MAP:
                raise ValueError(f"Unknown scaler '{scaler_name}'. Choose from: {list(SCALER_MAP)}")
            scaler = SCALER_MAP[scaler_name]()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)
            X_test = scaler.transform(X_test)
            scaler_path = os.path.join(out_dir, "scaler.joblib")
            joblib.dump(scaler, scaler_path)

        # Save processed arrays
        np.save(os.path.join(out_dir, "X_train.npy"), X_train)
        np.save(os.path.join(out_dir, "y_train.npy"), y_train)
        np.save(os.path.join(out_dir, "X_val.npy"), X_val)
        np.save(os.path.join(out_dir, "y_val.npy"), y_val)
        np.save(os.path.join(out_dir, "X_test.npy"), X_test)
        np.save(os.path.join(out_dir, "y_test.npy"), y_test)

        np.save(os.path.join(out_dir, "P_anchor_train.npy"), P_anchor_train)
        np.save(os.path.join(out_dir, "P_anchor_val.npy"), P_anchor_val)
        np.save(os.path.join(out_dir, "P_anchor_test.npy"), P_anchor_test)
        np.save(os.path.join(out_dir, "y_test_price.npy"), y_test_price)

        # Save metadata for reproducibility
        meta = {
            "ticker": t,
            "preprocess_id": preprocess_id,
            "field": field,
            "window_size": window_size,
            "horizon": horizon,
            "common_start": str(common_start.date()),
            "common_end": str(common_end.date()),
            "n_samples_total": int(len(X)),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "scaled": scale,
            "scaler": cfg["preprocessing"]["scaler"] if scale else None,
            "target_type": "diff",
            "target_transform": "first_differences",
            "target_reconstruct": "P_anchor + y_diff",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }

        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"{t}: saved processed arrays to {out_dir} | total={len(X)}")

    print("\nDone.")

if __name__ == "__main__":
    main()