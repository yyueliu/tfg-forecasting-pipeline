import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from functools import partial

from src.models.naive import NaiveDriftZero
from src.models.linear_regression import LinearRegressionModel
from src.models.xgboost import XGBoost
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel
from src.evaluation.metrics import METRIC_REGISTRY, DIFF_SPACE_METRICS
from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed
    
def load_processed(processed_dir, ticker):
    """
    Load train/val/test splits and diff-mode anchor arrays.
    X arrays are already scaled.
    """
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
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), P_anchor_test, y_test_price, meta, scaler_path

def evaluate(y_true, y_pred, metric_names: list) -> dict:
    """
    Compute the evaluation metrics for a set of predictions
    """
    return {
        name: METRIC_REGISTRY[name](y_true, y_pred)
        for name in metric_names
    } 

def main(config_path: str = "config/config.yaml", models=None):
    """
    Train all models on preprocessed data and write evaluation results.
    """
    # Unique identifier for this execution
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    cfg = load_config(config_path)
    assert cfg["target"]["type"] == "diff", (
        f"target.type='{cfg['target']['type']}' is not supported. Only 'diff' is supported."
    )
    metric_names = cfg["metrics"]

    seed = cfg["project"]["seed"]

    unknown = [m for m in metric_names if m not in METRIC_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown metrics in config: {unknown}")
    
    tickers = cfg["data"]["tickers"]
    processed_dir = cfg["paths"]["data_processed"]
    out_metrics = cfg["paths"]["outputs_metrics"]
    out_preds = cfg["paths"]["outputs_predictions"]
    models_dir = cfg["paths"]["models"]
    
    # Create output directories if they don't exist
    os.makedirs(out_metrics, exist_ok=True)
    os.makedirs(out_preds, exist_ok=True)

    xgb_hparams = cfg["xgboost"]
    lstm_hparams = cfg["lstm"]
    gru_hparams = cfg["gru"]
    
    # Store model classes so a fresh instance is created for each run
    model_classes = {
        "naive_zero": NaiveDriftZero,
        "linear_regression": LinearRegressionModel,
        "xgboost": partial(XGBoost, seed=seed, **xgb_hparams),
        "lstm": partial(LSTMModel, seed=seed, device=cfg["project"]["device"], **lstm_hparams),
        "gru": partial(GRUModel, seed=seed, device=cfg["project"]["device"], **gru_hparams),
    }

    # Store all results in structured form for the JSON report
    all_results = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        # Traceability fields, surfaced in the History view for web-triggered runs.
        "start": cfg["data"]["start"],
        "end": cfg["data"]["end"],
        "seed": seed,
        "window_size": cfg["features"]["window_size"],
        "split_ratios": {
            "train": cfg["split"]["train_ratio"],
            "val": cfg["split"]["val_ratio"],
            "test": cfg["split"]["test_ratio"],
        },
        "config": {
            "seed": seed,
            "window_size": cfg["features"]["window_size"],
            "train_ratio": cfg["split"]["train_ratio"],
            "val_ratio": cfg["split"]["val_ratio"],
            "test_ratio": cfg["split"]["test_ratio"],
            "tickers": tickers,
            "start": cfg["data"].get("start"),
            "end": cfg["data"].get("end"),
            "price_field": cfg["data"]["price_field"],
            "horizon": cfg["features"]["horizon"],
            "models_included": (
                list(models) if models is not None
                else list(model_classes.keys())
            ),
        },
        "tickers": {},
    }

    # Store flat rows for the CSV summary
    rows = []

    for ticker in tickers:
        # Load train, val, and test data for the current ticker
        (X_train, y_train), (X_val, y_val), (X_test, y_test), P_anchor_test, y_test_price, meta, scaler_path = load_processed(processed_dir, ticker)
        
        ticker_key = ticker.replace("^", "")
        os.makedirs(os.path.join(models_dir, ticker_key), exist_ok=True)
        
        # Save ground truth in diff space and price space
        np.save(os.path.join(out_preds, f"{ticker_key}_y_test_diff_{run_id}.npy"), y_test)
        np.save(os.path.join(out_preds, f"{ticker_key}_y_test_price_{run_id}.npy"), y_test_price)

        ticker_result = {
            "ticker": ticker,
            "preprocess_id": meta.get("preprocess_id"),
            "scaler_path": scaler_path,
            "meta": {
                "n_train": int(meta["n_train"]),
                "n_val": int(meta["n_val"]),
                "n_test": int(meta["n_test"]),
                "window_size": int(meta["window_size"]),
                "common_start": meta["common_start"],
                "common_end": meta["common_end"],
            },
            "models": {},
        }

        for name, model_class in model_classes.items():
            if models is not None and name not in models:
                continue
            model = model_class()

            # Reset the global RNG state before every model fit
            set_global_seed(seed)
            model.fit(X_train, y_train, X_val, y_val)

            ext = {"naive_zero": "json", "lstm": "pt", "gru": "pt"}.get(name, "joblib")
            model_path = os.path.join(models_dir, ticker_key, f"{name}.{ext}")
            model.save(model_path)

            y_pred_diff = model.predict(X_test)

            # Save predictions in diff space
            pred_diff_path = os.path.join(out_preds, f"{ticker_key}_{name}_y_pred_diff_{run_id}.npy")
            np.save(pred_diff_path, y_pred_diff)

            # Reconstructs the absolute predicted price for the next day
            y_pred_price = P_anchor_test + y_pred_diff
            pred_price_path = os.path.join(out_preds, f"{ticker_key}_{name}_y_pred_price_{run_id}.npy")
            np.save(pred_price_path, y_pred_price)

            price_metric_names = [m for m in metric_names if m not in DIFF_SPACE_METRICS]
            diff_metric_names = [m for m in metric_names if m in DIFF_SPACE_METRICS]
            metrics_dict = evaluate(y_test_price, y_pred_price, price_metric_names)
            if diff_metric_names:
                metrics_dict.update(evaluate(y_test, y_pred_diff, diff_metric_names))
            if name == "naive_zero":
                for m in DIFF_SPACE_METRICS:
                    if m in metrics_dict:
                        metrics_dict[m] = None
            metrics_dict["y_pred_diff_path"] = pred_diff_path

            if name == "naive_zero":
                hparams = {}
            elif name == "linear_regression":
                hparams = {}
            elif name == "xgboost":
                hparams = {
                    "n_estimators": int(model.model.n_estimators),
                    "max_depth": int(model.model.max_depth),
                    "learning_rate": float(model.model.learning_rate),
                    "early_stopping_rounds": model._early_stopping_rounds,
                }
            elif name in ("lstm", "gru"):
                hparams = {
                    "hidden_size": model.hidden_size,
                    "num_layers": model.num_layers,
                    "learning_rate": model.learning_rate,
                    "epochs": model.epochs,
                    "early_stopping_patience": model.early_stopping_patience,
                    "batch_size": model.batch_size,
                }
            else:
                hparams = {}
            metrics_dict["hparams"] = hparams

            ticker_result["models"][name] = metrics_dict

            # Add one summary row for the CSV report
            row = {"run_id": run_id, "ticker": ticker, "model": name}
            row.update({m: metrics_dict[m] for m in metric_names})
            rows.append(row)
        
        all_results["tickers"][ticker] = ticker_result
        print(f"Done {ticker}")

    # Hoist preprocess_id to the JSON root for direct traceability
    first_ticker = list(all_results["tickers"].keys())[0]
    all_results["preprocess_id"] = (
        all_results["tickers"][first_ticker].get("preprocess_id")
    )

    # Save detailed results in JSON format
    json_path = os.path.join(out_metrics, f"models_{run_id}.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Save tabular summary in CSV format
    df = pd.DataFrame(rows).sort_values(["ticker", "model"])
    csv_path = os.path.join(out_metrics, f"models_{run_id}.csv")
    df.to_csv(csv_path, index=False)

    print("Saved JSON:", json_path)
    print("Saved CSV:", csv_path)

if __name__ == "__main__":
    main()