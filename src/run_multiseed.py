import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from functools import partial

from src.models.naive import NaiveDriftZero
from src.models.xgboost import XGBoost
from src.models.lstm import LSTMModel
from src.models.gru import GRUModel
from src.evaluation.metrics import METRIC_REGISTRY, DIFF_SPACE_METRICS
from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed

SEEDS = [42, 216, 672, 888, 1111]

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
    
    return (
        (X_train, y_train), (X_val, y_val), (X_test, y_test), 
        P_anchor_test, y_test_price,
    )

def eval_all(y_test, y_test_price, y_pred_diff, P_anchor, metric_names):
    """
    Compute all metrics, routing diff-space metrics to diff arrays and all other metrics
    to reconstructed price arrays
    """
    y_pred_price = P_anchor + y_pred_diff
    results = {}
    for name in metric_names:
        if name in DIFF_SPACE_METRICS:
            results[name] = METRIC_REGISTRY[name](y_test, y_pred_diff)
        else:
            results[name] = METRIC_REGISTRY[name](y_test_price, y_pred_price)
    return results

def _aggregate(per_seed: dict, metric_names: list, naive_rmse: float) -> dict:
    """
    Return mean ± std (ddof=1) for every metric and RMSE ratio vs Naive
    """
    summary = {}
    for m in metric_names:
        vals = [per_seed[s][m] for s in SEEDS]
        summary[f"{m}_mean"] = float(np.mean(vals))
        summary[f"{m}_std"] = float(np.std(vals, ddof=1))
    ratio_vals = [per_seed[s]["rmse"] / naive_rmse for s in SEEDS]
    summary["ratio_rmse_naive_mean"] = float(np.mean(ratio_vals))
    summary["ratio_rmse_naive_std"] = float(np.std(ratio_vals, ddof=1))
    return summary

def main(config_path: str = "config/config.yaml"):
    """
    Train XGBoost, LSTM, and GRU across multiple random seeds and report aggregated metrics
    """
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg = load_config(config_path)

    assert cfg["target"]["type"] == "diff", (
        f"target.type='{cfg['target']['type']}' is not supported. Only 'diff' is supported."
    )

    # Require rmse in the config metric list for the ratio formula
    metric_names = cfg["metrics"]
    if "rmse" not in metric_names:
        raise ValueError("'rmse' must be listed in config metrics for ratio computation.")
    
    unknown = [m for m in metric_names if m not in METRIC_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown metrics in config: {unknown}")

    tickers = cfg["data"]["tickers"]
    processed_dir = cfg["paths"]["data_processed"]
    out_metrics = cfg["paths"]["outputs_metrics"]
    xgb_hparams = cfg["xgboost"]
    lstm_hparams = cfg["lstm"]
    gru_hparams = cfg["gru"]
    device = cfg["project"]["device"]
    
    os.makedirs(out_metrics, exist_ok=True)
    seeded_model_factories = {
        "xgboost": partial(XGBoost, **xgb_hparams),
        "lstm": partial(LSTMModel, device=device, **lstm_hparams),
        "gru": partial(GRUModel, device=device, **gru_hparams),
    }

    all_results = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seeds": SEEDS,
        "tickers": {},
    }
    summary_rows = []

    for ticker in tickers:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), P_anchor_test, y_test_price = load_processed(processed_dir, ticker)
        
        print(f"\n--- {ticker} ---")

        # Naive is deterministic (one run, no seed loop)
        naive_model = NaiveDriftZero()
        naive_model.fit(X_train, y_train, X_val, y_val)
        naive_metrics = eval_all(
            y_test, y_test_price,
            naive_model.predict(X_test),
            P_anchor_test, metric_names
        )
        
        naive_metrics["directional_accuracy"] = None

        ticker_result = {"ticker": ticker, "naive": naive_metrics}
        row = {"ticker": ticker}
        row.update({f"naive_{m}": naive_metrics[m] for m in metric_names})

        for model_name, factory in seeded_model_factories.items():
            per_seed: dict[int, dict] = {}

            for seed in SEEDS:
                set_global_seed(seed)
                model = factory(seed=seed)
                model.fit(X_train, y_train, X_val, y_val)
                per_seed[seed] = eval_all(
                    y_test, y_test_price,
                    model.predict(X_test),
                    P_anchor_test, metric_names,
                )
                print(
                    f" {model_name} seed={seed}"
                    f" rmse={per_seed[seed]['rmse']:.4f}"
                )
            
            summary = _aggregate(per_seed, metric_names, naive_metrics["rmse"])
            ticker_result[model_name] = {
                "seeds_raw": {str(s): per_seed[s] for s in SEEDS},
                "summary": summary,
            }
            row.update({f"{model_name}_{k}": v for k, v in summary.items()})

            print(
                f" {model_name}: rmse {summary['rmse_mean']:.4f}"
                f" ± {summary['rmse_std']:.4f}"
                f" ratio {summary['ratio_rmse_naive_mean']:.3f}"
                f" ± {summary['ratio_rmse_naive_std']:.3f}"
            )

        all_results["tickers"][ticker] = ticker_result
        summary_rows.append(row)

    json_path = os.path.join(out_metrics, f"multiseed_{run_id}.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    csv_path = os.path.join(out_metrics, f"multiseed_{run_id}.csv")
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    print("\nSaved JSON:", json_path)
    print("Saved CSV:", csv_path)

if __name__ == "__main__":
    main()