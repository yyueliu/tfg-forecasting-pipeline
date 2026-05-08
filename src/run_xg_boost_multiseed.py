import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

from src.models.naive import NaiveDriftZero
from src.models.xgboost import XGBoost
from src.evaluation.metrics import METRIC_REGISTRY
from src.utils.config import load_config
from src.utils.reproducibility import set_global_seed

SEEDS = [42, 216, 672, 888, 1111]

def load_processed(processed_dir: str, ticker: str):
    tdir = os.path.join(processed_dir, ticker.replace("^", ""))
    X_train = np.load(os.path.join(tdir, "X_train.npy"))
    y_train = np.load(os.path.join(tdir, "y_train.npy"))
    X_val = np.load(os.path.join(tdir, "X_val.npy"))
    y_val = np.load(os.path.join(tdir, "y_val.npy"))
    X_test = np.load(os.path.join(tdir, "X_test.npy"))
    y_test = np.load(os.path.join(tdir, "y_test.npy"))
    P_anchor_test = np.load(os.path.join(tdir, "P_anchor_test.npy")) 
    y_test_price = np.load(os.path.join(tdir, "y_test_price.npy")) 
    
    return (
        (X_train, y_train), (X_val, y_val), (X_test, y_test), 
        P_anchor_test, y_test_price,
    )

def eval_price(y_test_price, y_pred_diff, P_anchor, metric_names):
    y_pred_price = P_anchor + y_pred_diff
    return {
        name: METRIC_REGISTRY[name](y_test_price, y_pred_price)
        for name in metric_names
    }

def main():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg = load_config()

    assert cfg["target"]["type"] == "diff", (
        f"target.type='{cfg['target']['type']}' is not supported. Only 'diff' is supported."
    )

    # Require rmse in the config metric list for the ratio formula
    metric_names = cfg["metrics"]
    if "rmse" not in metric_names:
        raise ValueError("'rmse' must be listed in config metrics for ratio computation.")
    
    tickers = cfg["data"]["tickers"]
    processed_dir = cfg["paths"]["data_processed"]
    out_metrics = cfg["paths"]["outputs_metrics"]
    xgb_hparams = cfg["xgboost"]
    
    os.makedirs(out_metrics, exist_ok=True)

    all_results = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seeds": SEEDS,
        "tickers": {},
    }
    summary_rows = []

    for ticker in tickers:
        (X_train, y_train), (X_val, y_val), (X_test, y_test), P_anchor_test, y_test_price = load_processed(processed_dir, ticker)
        
        # Naive is deterministic
        naive_model = NaiveDriftZero()
        naive_model.fit(X_train, y_train, X_val, y_val)
        naive_metrics = eval_price(
            y_test_price, naive_model.predict(X_test), P_anchor_test, metric_names
        )

        # One XGBoost run per seed
        per_seed: dict[int, dict] = {}
        for seed in SEEDS:
            set_global_seed(seed)
            model = XGBoost(seed=seed, **xgb_hparams)
            model.fit(X_train, y_train, X_val, y_val)
            per_seed[seed] = eval_price(
                y_test_price, model.predict(X_test), P_anchor_test, metric_names
            )
            print(f"    {ticker} seed={seed} rmse={per_seed[seed]['rmse']:.4f}")

        # Generic aggregation over all configured metrics
        ticker_summary: dict = {}
        for m in metric_names:
            vals = [per_seed[s][m] for s in SEEDS]
            ticker_summary[f"{m}_mean"] = float(np.mean(vals))
            ticker_summary[f"{m}_std"] = float(np.std(vals, ddof=1))

        # RMSE ratio vs Naive 
        ratio_vals = [per_seed[s]["rmse"] / naive_metrics["rmse"] for s in SEEDS]
        ticker_summary["ratio_rmse_xgb_naive_mean"] = float(np.mean(ratio_vals))
        ticker_summary["ratio_rmse_xgb_naive_std"] = float(np.std(ratio_vals, ddof=1))

        all_results["tickers"][ticker] = {
            "ticker": ticker,
            "naive": naive_metrics,
            "seeds_raw": {str(s): per_seed[s] for s in SEEDS},
            "summary": ticker_summary,
        }

        row = {"ticker": ticker}
        row.update({f"naive_{m}": naive_metrics[m] for m in metric_names})
        row.update(ticker_summary)
        summary_rows.append(row)

        print(
            f"{ticker}: rmse {ticker_summary['rmse_mean']:.4f}"
            f" +/- {ticker_summary['rmse_std']:.4f}"
            f" ratio {ticker_summary['ratio_rmse_xgb_naive_mean']:.3f}"
            f" +/- {ticker_summary['ratio_rmse_xgb_naive_std']:.3f}\n"
        )

    json_path = os.path.join(out_metrics, f"xgboost_multiseed_{run_id}.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    csv_path = os.path.join(out_metrics, f"xgboost_multiseed_{run_id}.csv")
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    print("Saved JSON:", json_path)
    print("Saved CSV:", csv_path)

if __name__ == "__main__":
    main()