import os
import glob
import json
import numpy as np
import pandas as pd

from src.utils.config import load_config
from src.visualization import (
    plot_predictions,
    plot_metrics_comparison,
    plot_train_val_test_split,
    plot_residuals,
    build_metrics_table,
    save_figure,
    plot_timing_results,
    plot_multiseed_metrics_comparison,
    plot_rmse_ratio,
    plot_seed_strip,
)
from src.evaluation.metrics import DIFF_SPACE_METRICS

def _latest_metrics_json(metrics_dir):
    """
    Return path to the most recent models_*.json by lexicographic order.
    """
    candidates = sorted(glob.glob(os.path.join(metrics_dir, "models_*.json")))
    if not candidates:
        raise FileNotFoundError(f"No models_*.json found in {metrics_dir}")
    return candidates[-1]

def _latest_multiseed_json(metrics_dir):
    """
    Return path to the most recent multiseed_*.json by lexicographic order.
    """
    candidates = sorted(glob.glob(os.path.join(metrics_dir, "multiseed_*.json")))
    if not candidates:
        return None
    return candidates[-1]

def _run_id_from_path(json_path):
    """
    Extract run_id timestamp from a models_{run_id}.json filename.
    """
    return os.path.basename(json_path).replace("models_", "").replace(".json", "")

def _load_predictions(preds_dir, ticker_key, run_id):
    """
    Auto detect all model prediction files for ticker_key and run_id.
    Return {model_name: np.array} for price-space predictions only.
    """
    pattern = os.path.join(preds_dir, f"{ticker_key}_*_y_pred_price_{run_id}.npy")
    files = glob.glob(pattern)
    prefix = f"{ticker_key}_"
    suffix = f"_y_pred_price_{run_id}.npy"

    preds = {}
    for f in sorted(files):
        fname = os.path.basename(f)
        model_name = fname[len(prefix): -len(suffix)]
        preds[model_name] = np.load(f)

    # Ensure naive_zero is first for consistent color assignment
    ordered = {}
    if "naive_zero" in preds:
        ordered["naive_zero"] = preds.pop("naive_zero")
    ordered.update(preds)
    return ordered

def _load_raw_series(raw_dir, ticker, price_field):
    """
    Load full price series and date strings from the raw CSV.
    """
    csv_path = os.path.join(raw_dir, f"{ticker}.csv")
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    dates = df["Date"].dt.strftime("%Y-%m-%d").values
    prices = df[price_field].values.astype(float)
    return prices, dates

def _test_dates(raw_dates, meta):
    """
    Slice raw date strings to align with y_test_price.
    """
    start = meta["n_train"] + meta["n_val"] + meta["window_size"] + 1
    return raw_dates[start: start + meta["n_test"]]

def main():
    cfg = load_config()
    tickers = cfg["data"]["tickers"]
    raw_dir = cfg["paths"]["data_raw"]
    processed_dir = cfg["paths"]["data_processed"]
    preds_dir = cfg["paths"]["outputs_predictions"]
    metrics_dir = cfg["paths"]["outputs_metrics"]
    viz_dir = cfg["paths"].get("outputs_visualizations", "outputs/visualizations")
    price_field = cfg["data"]["price_field"]
    metric_names = cfg["metrics"]

    json_path = _latest_metrics_json(metrics_dir)
    run_id = _run_id_from_path(json_path)
    print(f"Using metrics file: {json_path} (run_id={run_id})")

    with open(json_path) as f:
        json_data = json.load(f)

    # Accumulate dicts for cross-ticker figures
    metrics_for_bar = {m: {} for m in metric_names}
    table_dict = {}

    generated = []

    for ticker in tickers:
        ticker_key = ticker.replace("^", "")
        ticker_label = ticker

        # Load ground truth from the run-id-specific file that matches the metrics report
        preprocess_id = json_data["tickers"][ticker_label]["preprocess_id"]
        y_true = np.load(os.path.join(processed_dir, ticker_key, f"y_test_price_{preprocess_id}.npy"))

        # Load metadata for date alignment
        with open(os.path.join(processed_dir, ticker_key, "metadata.json")) as f:
            meta = json.load(f)

        # Load raw series filtered to the common date range used in preprocessing
        raw_prices, raw_dates = _load_raw_series(raw_dir, ticker, price_field)
        common_start = meta["common_start"]
        common_end = meta["common_end"]
        mask = (raw_dates >= common_start) & (raw_dates <= common_end)
        raw_prices = raw_prices[mask]
        raw_dates = raw_dates[mask]

        t_dates = _test_dates(raw_dates, meta)

        # Load all model predictions for this ticker and run
        predictions = _load_predictions(preds_dir, ticker_key, run_id)

        out_ticker = os.path.join(viz_dir, ticker_key)

        # Predictions figure
        fig = plot_predictions(y_true, predictions, ticker_label, dates=t_dates)
        html_p = os.path.join(out_ticker, "predictions.html")
        png_p = os.path.join(out_ticker, "predictions.png")
        save_figure(fig, html_p, png_p)
        generated.append(html_p)

        # Residuals figure
        fig = plot_residuals(y_true, predictions, ticker_label, dates=t_dates)
        html_r = os.path.join(out_ticker, "residuals.html")
        png_r = os.path.join(out_ticker, "residuals.png")
        save_figure(fig, html_r, png_r)
        generated.append(html_r)

        # Train/Val/Test split figure
        train_end = meta["n_train"] + meta["window_size"]
        val_end = meta["n_train"] + meta["n_val"] + meta["window_size"]
        fig = plot_train_val_test_split(
            raw_prices, train_end, val_end, ticker_label, dates=raw_dates
        )
        html_s = os.path.join(out_ticker, "split.html")
        png_s = os.path.join(out_ticker, "split.png")
        save_figure(fig, html_s, png_s)
        generated.append(html_s)

        # Build accumulator dicts from JSON (strip non-metric keys)
        ticker_models = json_data["tickers"][ticker_label]["models"]
        table_dict[ticker_label] = {}
        for model_name, model_data in ticker_models.items():
            metric_vals = {k: model_data[k] for k in metric_names if k in model_data}
            table_dict[ticker_label][model_name] = metric_vals
            for m in metric_names:
                metrics_for_bar[m].setdefault(ticker_label, {})[model_name] = model_data[m]
        
        print(f"Done {ticker}")

    # Per-metric grouped bar charts
    metric_display = {
        "rmse": "RMSE", 
        "mae": "MAE", 
        "mape": "MAPE",
        "directional_accuracy": "Directional_Accuracy",
        }
    for m in metric_names:
        label = metric_display.get(m, m)
        bar_data = metrics_for_bar[m]
        if m in DIFF_SPACE_METRICS:
            bar_data = {
                t: {k: v for k, v in models.items() if k != "naive_zero"}
                for t, models in bar_data.items()
            }
        fig = plot_metrics_comparison(bar_data, label)
        html_m = os.path.join(viz_dir, f"metrics_{label}.html")
        png_m = os.path.join(viz_dir, f"metrics_{label}.png")
        save_figure(fig, html_m, png_m)
        generated.append(html_m)
    
    # Summary table
    fig = build_metrics_table(table_dict)
    html_t = os.path.join(viz_dir, "metrics_table.html")
    save_figure(fig, html_t)
    generated.append(html_t)

    timing_csv =  os.path.join(metrics_dir, "timing_latest.csv")
    if os.path.exists(timing_csv):
        timing_df = pd.read_csv(timing_csv)
        fig = plot_timing_results(timing_df)
        html_timing = os.path.join(viz_dir, "timing_benchmark.html")
        png_timing = os.path.join(viz_dir, "timing_benchmark.png")
        save_figure(fig, html_timing, png_timing)
        generated.append(html_timing)
    else:
        print("timing_latest.csv not found - skipping timing chart.")
    
    multiseed_json_path = _latest_multiseed_json(metrics_dir)
    if multiseed_json_path is not None:
        with open(multiseed_json_path) as f:
            ms_data = json.load(f)
        print(f"Using multiseed file: {multiseed_json_path}")
        ms_dir = os.path.join(viz_dir, "multiseed")
        metric_display = {
            "rmse": "RMSE",
            "mae": "MAE",
            "mape": "MAPE",
            "directional_accuracy": "Directional_Accuracy",
        }
        for m in metric_names:
            label = metric_display.get(m, m)
            fig = plot_multiseed_metrics_comparison(
                ms_data, m, include_naive=(m not in DIFF_SPACE_METRICS)
            )
            html_ms = os.path.join(ms_dir, f"multiseed_metrics_{label}.html")
            png_ms = os.path.join(ms_dir, f"multiseed_metrics_{label}.png")
            save_figure(fig, html_ms, png_ms)
            generated.append(html_ms)
        
        fig = plot_rmse_ratio(ms_data)
        html_ratio = os.path.join(ms_dir, "multiseed_rmse_ratio.html")
        png_ratio = os.path.join(ms_dir, "multiseed_rmse_ratio.png")
        save_figure(fig, html_ratio, png_ratio)
        generated.append(html_ratio)

        fig = plot_seed_strip(ms_data)
        html_strip = os.path.join(ms_dir, "multiseed_seed_strip.html")
        png_strip = os.path.join(ms_dir, "multiseed_seed_strip.png")
        save_figure(fig, html_strip, png_strip)
        generated.append(html_strip)
    else:
        print("No multiseed_*.json found - skipping multiseed charts.")
    
    print("\nGenerated files:")
    for p in generated:
        print(f"    {p}")
    
if __name__ == "__main__":
    main()