import os
import glob
import json
import shutil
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
    Return path to the most recent models_*.json by lexicographic order
    """
    candidates = sorted(glob.glob(os.path.join(metrics_dir, "models_*.json")))
    if not candidates:
        raise FileNotFoundError(f"No models_*.json found in {metrics_dir}")
    return candidates[-1]

def _latest_multiseed_json(metrics_dir):
    """
    Return path to the most recent multiseed_*.json by lexicographic order
    """
    candidates = sorted(glob.glob(os.path.join(metrics_dir, "multiseed_*.json")))
    return candidates[-1] if candidates else None

def _run_id_from_path(json_path):
    """
    Extract run_id timestamp from a models_{run_id}.json filename.
    """
    return os.path.basename(json_path).replace("models_", "").replace(".json", "")


def _save_versioned(fig, html_base, run_id, png_base=None):
    """
    Save a figure to both a run_id-stamped archive and a _latest stable alias
    """
    stamped_html = f"{html_base}_{run_id}.html"
    latest_html = f"{html_base}_latest.html"

    stamped_png = f"{png_base}_{run_id}.png" if png_base is not None else None
    latest_png = f"{png_base}_latest.png" if png_base is not None else None

    # Primary write, save_figure creates parent directories and handles kaleido
    save_figure(fig, stamped_html, stamped_png)

    # Stable alias, simple copy, always up to date
    shutil.copy2(stamped_html, latest_html)
    if stamped_png is not None and os.path.exists(stamped_png):
        shutil.copy2(stamped_png, latest_png)

    return stamped_html, latest_html

def _load_predictions(preds_dir, ticker_key, run_id):
    """
    Auto detect all model prediction files for ticker_key and run_id.
    """
    pattern = os.path.join(preds_dir, f"{ticker_key}_*_y_pred_price_{run_id}.npy")
    prefix = f"{ticker_key}_"
    suffix = f"_y_pred_price_{run_id}.npy"

    preds = {}
    for f in sorted(glob.glob(pattern)):
        fname = os.path.basename(f)
        model_name = fname[len(prefix): -len(suffix)]
        preds[model_name] = np.load(f)

    ordered = {}
    if "naive_zero" in preds:
        ordered["naive_zero"] = preds.pop("naive_zero")
    ordered.update(preds)
    return ordered

def _load_raw_series(raw_dir, ticker, price_field):
    """
    Load full price series and ISO date strings from the raw CSV
    """
    csv_path = os.path.join(raw_dir, f"{ticker}.csv")
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    dates  = df["Date"].dt.strftime("%Y-%m-%d").values
    prices = df[price_field].values.astype(float)
    return prices, dates

def _test_dates(raw_dates, meta):
    """
    Slice raw date strings to align with y_test_price.
    """
    start = meta["n_train"] + meta["n_val"] + meta["window_size"] + 1
    return raw_dates[start: start + meta["n_test"]]

METRIC_DISPLAY = {
    "rmse": "RMSE",
    "mae": "MAE",
    "mape": "MAPE",
    "directional_accuracy": "Directional_Accuracy",
}

def main(config_path: str = "config/config.yaml"):
    cfg = load_config(config_path)
    raw_dir = cfg["paths"]["data_raw"]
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

    # Use only the tickers present in the metrics JSON
    tickers = list(json_data["tickers"].keys())

    # Accumulators for cross-ticker figures
    metrics_for_bar = {m: {} for m in metric_names}
    table_dict = {}
    generated = []          # _latest paths shown in the final summary

    for ticker in tickers:
        ticker_key = ticker.replace("^", "")
        ticker_label = ticker

        y_true = np.load(
            os.path.join(preds_dir, f"{ticker_key}_y_test_price_{run_id}.npy")
        )

        meta = json_data["tickers"][ticker_label]["meta"]

        raw_prices, raw_dates = _load_raw_series(raw_dir, ticker, price_field)
        mask = (raw_dates >= meta["common_start"]) & (raw_dates <= meta["common_end"])
        raw_prices = raw_prices[mask]
        raw_dates = raw_dates[mask]
        t_dates = _test_dates(raw_dates, meta)

        predictions = _load_predictions(preds_dir, ticker_key, run_id)
        out_ticker = os.path.join(viz_dir, ticker_key)

        fig = plot_predictions(y_true, predictions, ticker_label, dates=t_dates)
        _, lh = _save_versioned(fig, 
                                os.path.join(out_ticker, "predictions"), run_id,
                                png_base=os.path.join(out_ticker, "predictions"))
        generated.append(lh)

        fig = plot_residuals(y_true, predictions, ticker_label, dates=t_dates)
        _, lh = _save_versioned(fig,
                                os.path.join(out_ticker, "residuals"), run_id,
                                png_base=os.path.join(out_ticker, "residuals"))
        generated.append(lh)

        train_end = meta["n_train"] + meta["window_size"]
        val_end = meta["n_train"] + meta["n_val"] + meta["window_size"]
        fig = plot_train_val_test_split(
            raw_prices, train_end, val_end, ticker_label, dates=raw_dates
        )
        _, lh = _save_versioned(fig,
                                os.path.join(out_ticker, "split"), run_id,
                                png_base=os.path.join(out_ticker, "split"))
        generated.append(lh)

        ticker_models = json_data["tickers"][ticker_label]["models"]
        table_dict[ticker_label] = {}
        for model_name, model_data in ticker_models.items():
            metric_vals = {k: model_data[k] for k in metric_names if k in model_data}
            table_dict[ticker_label][model_name] = metric_vals
            for m in metric_names:
                if m in model_data:
                    metrics_for_bar[m].setdefault(ticker_label, {})[model_name] = model_data[m]

        print(f"Done {ticker}")

    for m in metric_names:
        label = METRIC_DISPLAY.get(m, m)
        bar_data = metrics_for_bar[m]
        if m in DIFF_SPACE_METRICS:
            bar_data = {
                t: {k: v for k, v in models.items() if k != "naive_zero"}
                for t, models in bar_data.items()
            }
        fig = plot_metrics_comparison(bar_data, label)
        base = os.path.join(viz_dir, f"metrics_{label}")
        _, lh = _save_versioned(fig, base, run_id, png_base=base)
        generated.append(lh)

    fig = build_metrics_table(table_dict)
    base = os.path.join(viz_dir, "metrics_table")
    _, lh = _save_versioned(fig, base, run_id)   # no PNG — table widget doesn't export well
    generated.append(lh)

    timing_run_file = os.path.join(metrics_dir, f"timing_{run_id}.csv")
    timing_latest_file = os.path.join(metrics_dir, "timing_latest.csv")
    if not os.path.exists(timing_run_file) and os.path.exists(timing_latest_file):
        print(f"timing_{run_id}.csv not found — using timing_latest.csv as fallback.")
        timing_run_file = timing_latest_file
    if os.path.exists(timing_run_file):
        timing_df = pd.read_csv(timing_run_file)
        t_run_id = (
            str(timing_df["run_id"].iloc[0])
            if "run_id" in timing_df.columns and len(timing_df) > 0
            else run_id
        )
        fig = plot_timing_results(timing_df)
        base = os.path.join(viz_dir, "timing_benchmark")
        _, lh = _save_versioned(fig, base, t_run_id, png_base=base)
        generated.append(lh)
    else:
        print(f"timing_{run_id}.csv not found — skipping timing chart.")
   
    multiseed_json_path = os.path.join(metrics_dir, f"multiseed_{run_id}.json")
    if not os.path.exists(multiseed_json_path):
        candidates = sorted(glob.glob(os.path.join(metrics_dir, "multiseed_*.json")))
        if candidates:
            multiseed_json_path = candidates[-1]
            print(f"multiseed_{run_id}.json not found — using {os.path.basename(multiseed_json_path)} as fallback.")
    if os.path.exists(multiseed_json_path):
        with open(multiseed_json_path) as f:
            ms_data = json.load(f)

        ms_run_id = ms_data.get("run_id") or run_id
        print(f"Using multiseed file: {multiseed_json_path}")
        ms_dir = os.path.join(viz_dir, "multiseed")

        for m in metric_names:
            label = METRIC_DISPLAY.get(m, m)
            fig = plot_multiseed_metrics_comparison(
                ms_data, m, include_naive=(m not in DIFF_SPACE_METRICS)
            )
            base = os.path.join(ms_dir, f"multiseed_metrics_{label}")
            _, lh = _save_versioned(fig, base, ms_run_id, png_base=base)
            generated.append(lh)

        fig = plot_rmse_ratio(ms_data)
        base = os.path.join(ms_dir, "multiseed_rmse_ratio")
        _, lh = _save_versioned(fig, base, ms_run_id, png_base=base)
        generated.append(lh)

        fig = plot_seed_strip(ms_data)
        base = os.path.join(ms_dir, "multiseed_seed_strip")
        _, lh = _save_versioned(fig, base, ms_run_id, png_base=base)
        generated.append(lh)
    else:
        print(f"multiseed_{run_id}.json not found — skipping multiseed charts.")

    print("\nGenerated _latest files (Dashboard aliases):")
    for p in generated:
        print(f"    {p}")

if __name__ == "__main__":
    main()
