# Reproducible Benchmarking of ML and DL Models for Financial Time Series Forecasting

A pipeline that downloads, preprocesses, trains, evaluates, and visualizes five forecasting models on financial time series under strictly controlled, reproducible conditions.

---

## Overview

The pipeline covers the full forecasting workflow: raw price data is downloaded from Yahoo Finance, converted into a supervised learning format using sliding windows of first-differenced prices, and fed into five models that are all trained and evaluated under identical conditions. A single configuration file controls every setting (tickers, date range, split ratios, hyperparameters, random seed).

The six assets benchmarked are AAPL, MSFT, AMZN, TSLA, JPM, and ^GSPC. All tickers are trimmed to their overlapping date range before any split is made, so every model always sees the same trading days.

The five models compared are Naive (random-walk baseline), Linear Regression, XGBoost, LSTM, and GRU. The central design goal is fair comparison and full reproducibility: fixed seeds, identical data splits, no data leakage, and pinned dependencies. Every run produces timestamped output files so results are always traceable.

---

## Repository Structure

```
tfg-forecasting-pipeline/
├── .python-version                   # Python 3.9 version pin for pyenv
├── config/
│   └── config.yaml                   # Single source of truth for all settings
├── data/
│   ├── raw/                          # Downloaded CSVs, one per ticker (git-ignored)
│   └── processed/                    # NumPy arrays and metadata.json per ticker (git-ignored)
├── models/                           # Serialized model artifacts, one folder per ticker (git-ignored)
├── outputs/
│   ├── metrics/                      # JSON and CSV metric reports, one file per run (git-ignored)
│   ├── predictions/                  # Prediction arrays in diff and price space (git-ignored)
│   └── visualizations/               # HTML and PNG plots (git-ignored)
├── src/
│   ├── data/
│   │   ├── download.py               # Downloads raw OHLCV data from Yahoo Finance via yfinance
│   │   ├── load.py                   # Reads raw CSVs into DataFrames
│   │   └── preprocess.py             # Computes first differences, builds sliding windows, splits, scales
│   ├── evaluation/
│   │   └── metrics.py                # RMSE, MAE, MAPE, DA implementations and METRIC_REGISTRY
│   ├── features/
│   │   └── windowing.py              # Converts a price-diff series into (X, y) sliding windows
│   ├── models/
│   │   ├── base.py                   # BaseModel ABC: fit / predict / save / load
│   │   ├── naive.py                  # NaiveDriftZero (always predicts zero price change)
│   │   ├── linear_regression.py      # OLS linear regression on the lookback window
│   │   ├── xgboost.py                # XGBoost regressor with early stopping
│   │   ├── lstm.py                   # Single-layer LSTM with internal y-scaler and early stopping
│   │   └── gru.py                    # Single-layer GRU with internal y-scaler and early stopping
│   ├── utils/
│   │   ├── config.py                 # Loads config/config.yaml
│   │   └── reproducibility.py        # set_global_seed(): seeds random, NumPy, PyTorch, cuDNN
│   ├── visualization/
│   │   └── plots.py                  # Plotly figures: predictions, residuals, splits, metrics table, timing benchmark
│   ├── benchmark_timing.py           # Wall-clock training and inference timing benchmark for all five models
│   ├── run.py                        # Full pipeline orchestrator: preprocess → train → visualize
│   ├── run_models.py                 # Trains all five models and writes metric reports
│   ├── run_multiseed.py              # Multi-seed stability study for XGBoost, LSTM, and GRU
│   └── run_visualization.py          # Generates all plots from the latest metric report; also produces a timing benchmark chart and multiseed charts when the corresponding output files are present
├── requirements.txt                  # Pinned dependencies
└── README.md
```

---

## Requirements

Python 3.9 is required exactly. The recommended way to manage this is with [pyenv](https://github.com/pyenv/pyenv); the `.python-version` file in the project root will activate the correct version automatically.

```bash
# Clone the repository
git clone <repo-url>
cd tfg-forecasting-pipeline

# Create and activate a virtual environment
python3.9 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows

# Install all dependencies
pip install -r requirements.txt
```

---

## Configuration

`config/config.yaml` is the single source of truth. No code changes are needed to run the pipeline on different assets or time periods (edit the config file and re-run).

| Parameter | Default | Description |
|---|---|---|
| `data.tickers` | `["AAPL", "MSFT", "AMZN", "TSLA", "JPM", "^GSPC"]` | Yahoo Finance ticker symbols to download and benchmark |
| `data.start` | `"2015-01-09"` | Inclusive start date for the download window |
| `data.end` | `"2025-01-10"` | Inclusive end date for the download window |
| `data.price_field` | `"Adj Close"` | Column used as the price series for all models |
| `features.window_size` | `30` | Lookback window length (number of past daily price differences) |
| `features.horizon` | `1` | Forecast horizon; only `1` is supported |
| `project.seed` | `42` | Global random seed applied before every model training run |
| `project.device` | `cpu` | Execution device passed to PyTorch models (`cpu` or `cuda`) |
| `split.train_ratio` | `0.70` | Fraction of windowed samples used for training |
| `split.val_ratio` | `0.15` | Fraction used for validation (and early stopping) |
| `split.test_ratio` | `0.15` | Fraction held out for final evaluation |
| `metrics` | `["rmse", "mae", "mape", "directional_accuracy"]` | Metrics computed for every model and ticker |

---

## Usage

Run all commands from the project root. All scripts are invoked as modules so that the `src/` package is importable.

### Step 0 — Download raw data

**Must be run first, once, before anything else.** This step is not included in `python -m src.run`.

```bash
python -m src.data.download
```

Downloads one CSV per ticker to `data/raw/`. The files are git-ignored and must be present before preprocessing can run.

### Step 1 — Preprocess

```bash
python -m src.data.preprocess
```

- Finds the overlapping date range across all tickers and restricts every series to that window
- Computes first differences of the adjusted closing price
- Builds sliding windows of length `window_size` and splits them into train / val / test sets
- Fits a `StandardScaler` on the training features and applies it to val and test
- Saves `.npy` arrays, a fitted `scaler.joblib`, and a `metadata.json` to `data/processed/<ticker>/`

The `metadata.json` file contains a `preprocess_id` timestamp that is embedded in every subsequent metric report for traceability.

### Step 2 — Train and evaluate all models

```bash
python -m src.run_models
```

- Trains all five models for every ticker, in the order: naive → linear regression → XGBoost → LSTM → GRU
- Saves model artifacts to `models/<ticker>/`
- Saves test-set predictions (both diff space and reconstructed price space) to `outputs/predictions/`
- Writes metric results to `outputs/metrics/models_<run_id>.json` and `models_<run_id>.csv`

### Step 3 — Visualize results

```bash
python -m src.run_visualization
```

Reads the most recent `models_*.json` file automatically and produces:

- **Per ticker:** prediction overlays, residual plots, and a train/val/test split view
- **Cross-ticker:** grouped bar charts for each metric, and a summary metrics table
- **Timing benchmark:** side-by-side bar charts of training time and per-instance inference time, produced if `outputs/metrics/timing_latest.csv` is present (i.e. after running the timing benchmark step below)
- **Multi-seed charts:** grouped bar charts of mean ± 1 std per metric, RMSE/naive RMSE ratio bars, and a per-seed RMSE ratio strip plot, produced automatically if a `multiseed_*.json` is present in `outputs/metrics/` (i.e. after running the multi-seed stability study); saved to `outputs/visualizations/multiseed/`

All figures are saved to `outputs/visualizations/` as `.html` (interactive) and `.png` (requires `kaleido`, which is included in `requirements.txt`).

### Full pipeline (Steps 1–3 in sequence)

After Step 0 has been run at least once:

```bash
python -m src.run
```

Runs preprocess → train/evaluate → visualize in sequence.

### Multi-seed stability study (optional)

Run after Step 1 (preprocessing must be complete):

```bash
python -m src.run_multiseed
```

Trains XGBoost, LSTM, and GRU each across five fixed seeds (`[42, 216, 672, 888, 1111]`). For each model and ticker it reports mean ± std for every metric and the RMSE ratio relative to the naive baseline. The naive baseline is deterministic and run once. Results are written to `outputs/metrics/multiseed_<run_id>.json` and `.csv`.

### Timing benchmark (optional)

Run after Step 1 (preprocessing must be complete):

```bash
python -m src.benchmark_timing
```

- Uses the same hyperparameters and seed defined in `config/config.yaml`; `TICKER_IDX`, `TRAIN_REPS` (5 repetitions), and `INFER_REPS` (100 repetitions) are module-level constants at the top of the script that can be adjusted there without touching any logic
- Runs on a single ticker (the first in `data.tickers`, controlled by `TICKER_IDX = 0` at the top of the script); one ticker is sufficient because all tickers share the same overlapping date range and therefore identical array shapes (n_train × window_size, n_test × window_size)
- Measures **training time**: wall-clock duration of the full `fit()` call using `time.perf_counter()`, repeated 5 times per model; reports mean ± std (ddof=1) in seconds
- Measures **inference time per instance**: wall-clock duration of the full `predict()` call divided by the number of test samples, repeated 100 times per model; reports mean ± std (ddof=1) in milliseconds
- stdout is suppressed during timed `fit()` and `predict()` calls to prevent LSTM and GRU epoch logs from adding I/O overhead to the wall-clock measurement
- Writes `outputs/metrics/timing_<run_id>.csv` (timestamped archive) and `outputs/metrics/timing_latest.csv` (stable reference, always overwritten); re-running Step 3 afterwards produces `outputs/visualizations/timing_benchmark.html / .png`

---

## Models

All five models share the `BaseModel` interface (`fit`, `predict`, `save`, `load`) and are evaluated on the same held-out test set under the same seed.

| Model name | Class | Backend | Serialization | Early stopping |
|---|---|---|---|---|
| `naive_zero` | `NaiveDriftZero` | NumPy | `.json` | No |
| `linear_regression` | `LinearRegressionModel` | scikit-learn | `.joblib` | No |
| `xgboost` | `XGBoost` | XGBoost | `.joblib` | Yes (val RMSE) |
| `lstm` | `LSTMModel` | PyTorch | `.pt` | Yes (val loss) |
| `gru` | `GRUModel` | PyTorch | `.pt` | Yes (val loss) |

All models predict the *first difference* of the adjusted closing price (i.e. the daily price change), not the raw price level. Before computing metrics, the pipeline reconstructs the predicted price by adding the predicted change to the last known price in the input window (`P_anchor + y_pred_diff`).

---

## Metrics

All metrics are computed on the held-out test set. RMSE, MAE, and MAPE are evaluated in **price space** (reconstructed from predicted differences). Directional Accuracy is evaluated in **diff space** (raw predicted differences).

| Metric | Definition | Space |
|---|---|---|
| **RMSE** | √(mean((ŷ − y)²)) | Price space |
| **MAE** | mean(\|ŷ − y\|) | Price space |
| **MAPE** | mean(\|ŷ − y\| / \|y\|) × 100 | Price space |
| **Directional Accuracy (DA)** | % of test days where sign(ŷ_diff) = sign(y_diff), excluding flat days (y_diff = 0) | Diff space |

Naive is excluded from Directional Accuracy comparisons in the visualization output. Naive always predicts zero price change, so its predicted direction is always sign(0) = 0, which never matches an actual up (+1) or down (−1) move, making the DA score uninformative for this baseline.

---

## Reproducibility

The pipeline uses several mechanisms to ensure that identical inputs always produce identical outputs:

- **Global seed** — `project.seed = 42` in the config is passed to `set_global_seed()` immediately before every individual model `fit()` call, so each model trains from an identical RNG state regardless of how many models or tickers have been processed before it.
- **`set_global_seed()`** — seeds Python's `random`, NumPy, PyTorch (`manual_seed`, `cuda.manual_seed_all`), and cuDNN (`deterministic = True`, `benchmark = False`).
- **XGBoost** — `random_state` is set explicitly and `n_jobs=1` eliminates thread-order variation.
- **LSTM / GRU** — `set_global_seed()` is called at the start of each `fit()` call; the DataLoader uses a seeded `torch.Generator` to fix shuffle order; `torch.set_num_threads(1)` eliminates floating-point non-determinism from parallel CPU operations.
- **No data leakage** — the `StandardScaler` for input features is fitted on training data only, then applied to val and test. LSTM and GRU have an additional internal scaler for the target variable, also fitted on training labels only.
- **Common date range** — all tickers are restricted to the same overlapping window before any split is made, so the split boundaries are identical across assets.
- **`preprocess_id` traceability** — each preprocessing run stamps a `preprocess_id` in `metadata.json`. This ID is embedded in every metric report (`models_*.json`), so any result can be linked back to the exact data run that produced it.
- **Pinned dependencies** — `requirements.txt` locks exact versions for all packages.
- **Pinned Python version** — `.python-version` pins Python 3.9 for pyenv.
- **Timing benchmark isolation** — stdout is suppressed during every timed `fit()` and `predict()` call so that LSTM and GRU epoch-log I/O does not inflate the wall-clock measurement. The same seed and hyperparameters from `config/config.yaml` are used, so timing results are reproducible under identical hardware and software conditions. The ticker used, seed, window size, and device are recorded in the CSV alongside the measurements.

---

## Outputs

After a full run the following files are produced:

```
outputs/
├── metrics/
│   ├── models_<run_id>.json          # Detailed per-ticker, per-model metric results
│   ├── models_<run_id>.csv           # Flat tabular summary of the same results
│   ├── multiseed_<run_id>.json       # Per-seed raw results + mean/std summary
│   ├── multiseed_<run_id>.csv        # Flat tabular summary of multi-seed results
│   ├── timing_<run_id>.csv           # Per-model training and inference timing results
│   └── timing_latest.csv             # Stable reference always pointing to the most recent timing run
├── predictions/
│   ├── <ticker>_y_test_diff_<run_id>.npy         # Ground-truth differences
│   ├── <ticker>_y_test_price_<run_id>.npy        # Ground-truth reconstructed prices
│   ├── <ticker>_<model>_y_pred_diff_<run_id>.npy # Model predictions in diff space
│   └── <ticker>_<model>_y_pred_price_<run_id>.npy# Model predictions in price space
└── visualizations/
    ├── <ticker>/
    │   ├── predictions.html / .png   # Prediction overlays on the test set
    │   ├── residuals.html / .png     # Residual plots per model
    │   └── split.html / .png        # Full price series with train/val/test split marked
    ├── metrics_RMSE.html / .png      # Cross-ticker grouped bar chart
    ├── metrics_MAE.html / .png
    ├── metrics_MAPE.html / .png
    ├── metrics_Directional_Accuracy.html / .png
    ├── metrics_table.html            # Summary table of all metrics across all tickers and models (HTML only — the interactive table widget does not export to a static PNG)
    ├── timing_benchmark.html / .png  # Side-by-side bar charts of training time and per-instance inference time (log scale; produced when timing_latest.csv is present)
    └── multiseed/                    # Produced when a multiseed_*.json is present (i.e. after running the multi-seed stability study)
        ├── multiseed_metrics_RMSE.html / .png
        ├── multiseed_metrics_MAE.html / .png
        ├── multiseed_metrics_MAPE.html / .png
        ├── multiseed_metrics_Directional_Accuracy.html / .png  # Naive excluded (DA is uninformative for the zero-change baseline)
        ├── multiseed_rmse_ratio.html / .png                    # Mean RMSE / naive RMSE per model per ticker ± 1 std, with a dashed baseline at 1.0
        └── multiseed_seed_strip.html / .png                    # Per-seed RMSE ratio strip plot, one subplot per model
models/
└── <ticker>/
    ├── naive_zero.json
    ├── linear_regression.joblib
    ├── xgboost.joblib
    ├── lstm.pt
    └── gru.pt
```

`<run_id>` is a `YYYYMMDD_HHMMSS` timestamp. Old results are never overwritten.

---

## Known Limitations

- **Single static split.** The pipeline uses one fixed chronological train/val/test split. Walk-forward or expanding-window validation is not implemented. This is a design choice to keep the comparison controlled and the pipeline simple, not a financial modelling decision.
- **Univariate input only.** Each model receives a window of past price differences for a single asset. The pipeline is intentionally minimal on the feature side so that differences in performance can be attributed to the model architecture, not to feature engineering.
- **Horizon is fixed at 1.** Multi-step forecasting is not supported. The `features.horizon` parameter must remain set to `1`.
- **Device support is CPU-only in practice.** `project.device` accepts `cpu` or `cuda`, but the pipeline has only been tested on CPU. GPU support is architectually in place (tensors moved via `.to(device)`) but has not been validated.
- **Timing measurements for fast models are noise-dominated.** The training time for Naive (< 1 µs) and the inference time for Naive and Linear Regression (< 1 µs per instance) are shorter than what `time.perf_counter()` can reliably resolve under OS scheduling jitter. At these timescales the measured values should be read as lower bounds on algorithmic cost, not precise timings. Measurements for XGBoost (tens of milliseconds), LSTM, and GRU (seconds) are in a range where wall-clock timing is reliable.
