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

def main():
    # Unique identifier for this execution
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    cfg = load_config()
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
        "tickers": {},
    }

    # Store flat rows for the CSV summary
    rows = []

    for ticker in tickers:
        # Load train and test data for the current ticker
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
            "models": {},
        }

        for name, model_class in model_classes.items():
            model = model_class()
            
            # Train the model and generate predictions on the test set
            set_global_seed(seed)
            model.fit(X_train, y_train, X_val, y_val)

            ext = {"naive_zero": "json", "lstm": "pt", "gru": "pt"}.get(name, "joblib")
            model_path = os.path.join(models_dir, ticker_key, f"{name}.{ext}")
            model.save(model_path)

            y_pred_diff = model.predict(X_test)

            # Save predictions in diff space
            pred_diff_path = os.path.join(out_preds, f"{ticker_key}_{name}_y_pred_diff_{run_id}.npy")
            np.save(pred_diff_path, y_pred_diff)

            # Reconstruct price and evaluate in price space
            y_pred_price = P_anchor_test + y_pred_diff
            pred_price_path = os.path.join(out_preds, f"{ticker_key}_{name}_y_pred_price_{run_id}.npy")
            np.save(pred_price_path, y_pred_price)

            price_metric_names = [m for m in metric_names if m not in DIFF_SPACE_METRICS]
            diff_metric_names = [m for m in metric_names if m in DIFF_SPACE_METRICS]
            metrics_dict = evaluate(y_test_price, y_pred_price, price_metric_names)
            if diff_metric_names:
                metrics_dict.update(evaluate(y_test, y_pred_diff, diff_metric_names))
            metrics_dict["y_pred_diff_path"] = pred_diff_path

            ticker_result["models"][name] = metrics_dict

            # Add one summary row for the CSV report
            row = {"run_id": run_id, "ticker": ticker, "model": name}
            row.update({m: metrics_dict[m] for m in metric_names})
            rows.append(row)
        
        all_results["tickers"][ticker] = ticker_result
        print(f"Done {ticker}")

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