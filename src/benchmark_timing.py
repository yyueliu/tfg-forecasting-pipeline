import contextlib
import io
import json
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime
from functools import partial

from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed
from src.models.naive import NaiveDriftZero
from src.models.linear_regression import LinearRegressionModel
from src.models.xgboost import XGBoost
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel

TRAIN_REPS = 5 # training runs
INFER_REPS = 100 # inference runs
TICKER_IDX = 0 # run timing on a single ticker (identical array shapes across assets)

def load_processed(processed_dir: str, ticker: str):
    tdir = os.path.join(processed_dir, ticker.replace("^", ""))
    with open(os.path.join(tdir, "metadata.json")) as f:
        meta = json.load(f)

    X_train = np.load(os.path.join(tdir, "X_train.npy"))
    y_train = np.load(os.path.join(tdir, "y_train.npy"))
    X_val = np.load(os.path.join(tdir, "X_val.npy"))
    y_val = np.load(os.path.join(tdir, "y_val.npy"))
    X_test = np.load(os.path.join(tdir, "X_test.npy"))
    y_test = np.load(os.path.join(tdir, "y_test.npy"))
    P_anchor_test = np.load(os.path.join(tdir, "P_anchor_test.npy")) 
    y_test_price = np.load(os.path.join(tdir, f"y_test_price_{meta['preprocess_id']}.npy"))
    scaler_path = os.path.join(tdir, "scaler.joblib")
    
    return (
        (X_train, y_train), 
        (X_val, y_val), 
        (X_test, y_test), 
        P_anchor_test, 
        y_test_price, 
        meta, 
        scaler_path,
    )

@contextlib.contextmanager
def _silence_stdout():
    """
    Redirect Python level stdout for the duration of the block
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield

def _time_fit(model_factory, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, seed: int, repeats: int) -> np.ndarray:
    """
    Return an array of repeats wall-clock fit() durations in seconds
    """
    times = []
    for _ in range(repeats):
        model = model_factory()
        # Re-seed before every repetition so each training run starts from an identical RNG state
        set_global_seed(seed)
        with _silence_stdout():
            t0 = time.perf_counter()
            model.fit(X_train, y_train, X_val, y_val)
            t1 = time.perf_counter()
        times.append(t1 - t0)
    return np.array(times)

def _time_predict(model, X_test: np.ndarray, repeats: int) -> np.ndarray:
    """
    Return an array of repeats per instance predict() durations in milliseconds
    """
    n = len(X_test)

    # Warm-up call (excluded from timing) to absorb one-time costs
    with _silence_stdout():
        model.predict(X_test)

    times = []
    for _ in range(repeats):
        with _silence_stdout():
            t0 = time.perf_counter()
            model.predict(X_test)
            t1 = time.perf_counter()
        # Normalise to per instance milliseconds
        times.append((t1 - t0) / n * 1_000)
    return np.array(times)

def main(config_path: str = "config/config.yaml"):
    # Unique identifier
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    cfg = load_config(config_path)
    seed = cfg["project"]["seed"]
    device = cfg["project"]["device"]
    processed_dir = cfg["paths"]["data_processed"]
    out_metrics = cfg["paths"]["outputs_metrics"]

    xgb_hparams = cfg["xgboost"]
    lstm_hparams = cfg["lstm"]
    gru_hparams = cfg["gru"]
    window_size = cfg["features"]["window_size"]

    ticker = cfg["data"]["tickers"][TICKER_IDX]
    print(f"Benchmarking on ticker: {ticker} (TICKER_IDX={TICKER_IDX})")

    (X_train, y_train), (X_val, y_val), (X_test, y_test), P_anchor_test, y_test_price, meta, scaler_path = load_processed(processed_dir, ticker)

    print(
        f" n_train={len(X_train)} n_vals={len(X_val)} "
        f"n_test={len(X_test)} window_size={X_train.shape[1]}"
    )

    # Mirrors run_models.py
    model_factories = {
        "naive_zero": NaiveDriftZero,
        "linear_regression": LinearRegressionModel,
        "xgboost": partial(XGBoost, seed=seed, **xgb_hparams),
        "lstm": partial(LSTMModel, seed=seed, device=device, **lstm_hparams),
        "gru": partial(GRUModel, seed=seed, device=device, **gru_hparams),
    }

    rows = []

    for name, factory in model_factories.items():
        print(f"\n[{name}]")
        
        # Training time
        print(f" fit() x {TRAIN_REPS} ...", flush=True)
        train_times = _time_fit(factory, X_train, y_train, X_val, y_val, seed, TRAIN_REPS)
        train_mean = float(np.mean(train_times))
        train_std = float(np.std(train_times, ddof=1))

        # Inference time
        set_global_seed(seed)
        inference_model = factory()
        with _silence_stdout():
            inference_model.fit(X_train, y_train, X_val, y_val)
        
        print(f" predict() x {INFER_REPS} ...", flush=True)
        infer_times = _time_predict(inference_model, X_test, INFER_REPS)
        infer_mean = float(np.mean(infer_times))
        infer_std = float(np.std(infer_times, ddof=1))

        print(
            f" train: {train_mean:.3f}s ± {train_std:.3f}s  |   "
            f"infer: {infer_mean:.4f}ms ± {infer_std:.4f}ms per instance"
        )

        rows.append({
            "run_id": run_id,
            "ticker": ticker,
            "ticker_idx": TICKER_IDX,
            "seed": seed,
            "window_size": window_size,
            "device": device,
            "model": name,
            "train_time_mean_s": train_mean,
            "train_time_std_s": train_std,
            "infer_time_mean_ms": infer_mean,
            "infer_time_std_ms": infer_std,
            "train_repeats": TRAIN_REPS,
            "infer_repeats": INFER_REPS,
            "n_train": len(X_train),
            "n_test": len(X_test),
        })

    os.makedirs(out_metrics, exist_ok=True)
    df = pd.DataFrame(rows)

    # Timestamped path for archiving
    timestamped_path = os.path.join(out_metrics, f"timing_{run_id}.csv")
    latest_path = os.path.join(out_metrics, "timing_latest.csv")

    df.to_csv(timestamped_path, index=False)
    df.to_csv(latest_path, index=False)

    print(f"\nSaved: {timestamped_path}")
    print(f"Saved: {latest_path}")

if __name__ == "__main__":
    main()
