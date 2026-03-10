import os
import json
import yaml
import numpy as np
import pandas as pd
from datetime import datetime

from src.models.naive import NaiveLastValue
from src.models.linear_regression import LinearRegressionModel
from src.evaluation.metrics import rmse, mae, mape

def load_config(path="config/config.yaml"):
    """
    Load the YAML configuration file
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
def load_processed(processed_dir, ticker):
    """
    Load the processed train, validation and test splits for one ticker
    """
    tdir = os.path.join(processed_dir, ticker.replace("^", ""))
    
    X_train = np.load(os.path.join(tdir, "X_train.npy"))
    y_train = np.load(os.path.join(tdir, "y_train.npy"))
    X_val = np.load(os.path.join(tdir, "X_val.npy"))
    y_val = np.load(os.path.join(tdir, "y_val.npy"))
    X_test = np.load(os.path.join(tdir, "X_test.npy"))
    y_test = np.load(os.path.join(tdir, "y_test.npy"))
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def evaluate(y_true, y_pred):
    """
    Compute the evaluation metrics for a set of predictions
    """
    return {
        "rmse": rmse(y_true, y_pred), 
        "mae": mae(y_true, y_pred), 
        "mape": mape(y_true, y_pred),
    } 

def main():
    # Unique identifier for this execution
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    cfg = load_config()
    tickers = cfg["data"]["tickers"]

    processed_dir = cfg["paths"]["data_processed"]
    out_metrics = cfg["paths"]["outputs_metrics"]
    out_preds = cfg["paths"]["outputs_predictions"]
    
    # Create output directories if they don't exist
    os.makedirs(out_metrics, exist_ok=True)
    os.makedirs(out_preds, exist_ok=True)
    
    # Store model classes so a fresh instance is created for each run
    model_classes = {
        "naive_last": NaiveLastValue,
        "linear_regression": LinearRegressionModel,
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
        (X_train, y_train), (_, _), (X_test, y_test) = load_processed(processed_dir, ticker)
        
        ticker_key = ticker.replace("^", "")
        
        # Save the test targets so predictions can be compared later
        y_test_path = os.path.join(out_preds, f"{ticker_key}_y_test_{run_id}.npy")
        np.save(y_test_path, y_test)

        ticker_result = {
            "ticker": ticker,
            "y_test_path": y_test_path,
            "models": {},
        }

        for name, model_class in model_classes.items():
            model = model_class()
            
            # Train the model and generate predictions on the test set
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Save predictions for later analysis or plotting
            pred_path = os.path.join(out_preds, f"{ticker_key}_{name}_y_pred_{run_id}.npy")
            np.save(pred_path, y_pred)

            # Compute evaluation metrics
            metrics_dict = evaluate(y_test, y_pred)
            metrics_dict["y_pred_path"] = pred_path

            ticker_result["models"][name] = metrics_dict

            # Add one summary row for the CSV report
            rows.append({
                "run_id": run_id,
                "ticker": ticker, 
                "model": name,
                "rmse": metrics_dict["rmse"],
                "mae": metrics_dict["mae"],
                "mape": metrics_dict["mape"],
            })
        
        all_results["tickers"][ticker] = ticker_result
        print(f"Done {ticker}")

    # Save detailed results in JSON format
    json_path = os.path.join(out_metrics, f"baselines_{run_id}.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Save tabular summary in CSV format
    df = pd.DataFrame(rows).sort_values(["ticker", "model"])
    csv_path = os.path.join(out_metrics, f"baselines_{run_id}.csv")
    df.to_csv(csv_path, index=False)

    print("Saved JSON:", json_path)
    print("Saved CSV:", csv_path)

if __name__ == "__main__":
    main()