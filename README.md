## Reproducible Benchmarking of ML and DL Models for Financial Time Series Forecasting

A reproducible benchmarking pipeline for financial time series forecasting, built as part of a Bachelor's Thesis in Computer Science and Engineering at University of Seville.

The pipeline downloads stock price data, preprocesses it into a supervised learning format, and trains five models all under the same conditions. Every experiment is controlled by a single configuration file and produces timestamped outputs, so results are always traceable and reproducible.

---

## Motivation

Comparing forecasting models on financial data is harder than it looks:

- **Noisy data.** Daily stock prices are dominated by noise. A naive model that simply predicts tomorrow's price as today's price is surprisingly hard to beat, and many published models fail to do so.
- **Irreproducible results.** Studies often report a single result from one random seed, use different data splits for different models, or leave hyperparameters undocumented, making it hard to verify or extend their findings.
- **Unfair comparisons.** When models are not evaluated under identical conditions, any observed differences in performance may reflect the setup rather than the model itself.

This project addresses all three issues. Every model is trained on the same data windows, evaluated on the same held out test set, and run under fixed and documented random seeds. All settings live in one configuration file, and every run produces uniquely named output files so nothing is accidentally overwritten.

---

## Repository Structure
```
tfg-forecasting-pipeline/
├── config/
│   └── config.yaml               # All settings: tickers, date range, splits, hyperparameters
├── data/
│   ├── raw/                      # Downloaded CSVs, one per ticker (git-ignored)
│   └── processed/                # Preprocessed NumPy arrays and metadata (git-ignored)
├── models/                       # Saved model files, one folder per ticker (git-ignored)
├── outputs/
│   ├── metrics/                  # JSON and CSV metric reports, one per run (git-ignored)
│   ├── predictions/              # Prediction arrays in diff and price space (git-ignored)
│   ├── reports/                  # (reserved)
│   └── visualizations/           # HTML and PNG plots (git-ignored)
├── src/
│   ├── data/
│   │   ├── download.py           # Downloads raw OHLCV data from Yahoo Finance
│   │   ├── load.py               # Reads raw CSVs into DataFrames
│   │   └── preprocess.py         # Builds sliding windows; enforces common date range; stamps preprocess_id
│   ├── evaluation/
│   │   └── metrics.py            # RMSE, MAE, MAPE and metric registry
│   ├── features/
│   │   └── windowing.py          # Converts a price series into (X, y) sliding windows
│   ├── models/
│   │   ├── base.py               # BaseModel interface: fit / predict / save / load
│   │   ├── naive.py              # NaiveDriftZero, always predicts zero price change
│   │   ├── linear_regression.py  # OLS linear regression on the lookback window
│   │   ├── xgboost.py            # XGBoost regressor with early stopping
│   │   ├── lstm.py               # Single-layer LSTM with internal StandardScaler
│   │   └── gru.py                # Single-layer GRU with internal StandardScaler
│   ├── utils/
│   │   ├── config.py             # Loads config/config.yaml
│   │   └── reproducibility.py    # set_global_seed(): seeds random, NumPy, PyTorch, cuDNN
│   ├── visualization/
│   │   └── plots.py              # Plotly figures: predictions, residuals, splits, metrics table
│   ├── run.py                    # Full pipeline orchestrator: runs preprocess → train → visualize
│   ├── run_models.py             # Trains all five models and writes metric reports
│   ├── run_xg_boost_multiseed.py # XGBoost stability study across multiple seeds
│   └── run_visualization.py      # Generates all plots from the latest metric report
└── requirements.txt              # Pinned dependencies
```

---

## Models Implemented

All five models share the same `BaseModel` interface (`fit`, `predict`, `save`, `load`) and are evaluated under identical conditions.

| Model | File | Description |
|---|---|---|
| `naive_zero` | `src/models/naive.py` | Predicts zero price change at every step (the random-walk baseline) |
| `linear_regression` | `src/models/linear_regression.py` | OLS regression over the lookback window of price differences |
| `xgboost` | `src/models/xgboost.py` | Gradient-boosted trees with early stopping on validation RMSE |
| `lstm` | `src/models/lstm.py` | Single-layer LSTM with internal scaler and early stopping |
| `gru` | `src/models/gru.py` | Single-layer GRU (same design as LSTM but with fewer parameters) |

> **Note on the target variable.** All models predict the *first difference* of the adjusted closing price (i.e. the price change), not the raw price. Before computing metrics, the pipeline reconstructs the predicted price by adding the predicted change to the last known price.

---

## Assets / Datasets 

Data is fetched from Yahoo Finance via `yfinance` at runtime. The tickers, date range, and target field are all configured in [`config/config.yaml`](config/config.yaml):

```yaml
data:
  tickers: [...]           # Yahoo Finance ticker symbols
  start: "YYYY-MM-DD"      # Inclusive start date
  end:   "YYYY-MM-DD"      # Inclusive end date
  price_field: "Adj Close"
```

A few things worth knowing about the data:

- **Common data range.** Different tickers may have different trading history. The preprocessing step finds the overlapping data range across all tickers and restricts every series to that window, so all models are always compared on the same dates.
- **Stored after preprocessing.** The actual common start and end dates are saved in `data/processed/<ticker>/metadata.json` after the preprocess step runs.
- **Git-ignored.** Both `data/raw/` and `data/processed/` are git-ignored. Run the download and preprocess steps to populate them.

---

# Installation

**Requirements:** Python 3.9.
 
```bash
# Clone the repository
git clone <repo-url>
cd tfg-forecasting-pipeline
 
# Create and activate a virtual environment
python3.9 -m venv .venv
source .venv/bin/activate    # macOS / Linux
# .venv\Scripts\activate     # Windows
 
# Install all dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

> **To run the pipeline on different assets or time periods, edit `config.yaml`. No code changes are needed.**

Run all commands from the project root. Scripts are invoked as modules so that the `src/` package is importable.

### Step 1 — Download raw data
 
```bash
python -m src.data.download
```
 
Downloads one CSV per ticker to `data/raw/`.
 
### Step 2 — Preprocess
 
```bash
python -m src.data.preprocess
```
 
- Finds the common date range across all tickers
- Computes first differences of the adjusted closing price
- Builds sliding windows and splits them into train / val / test sets
- Saves `.npy` arrays and `metadata.json` to `data/processed/<ticker>/`

### Step 3 — Train and evaluate
 
```bash
python -m src.run_models
```
 
- Trains all five models for every ticker
- Saves model files to `models/<ticker>/`
- Writes metric results to `outputs/metrics/models_<run_id>.json` and `.csv`
- The `preprocess_id` from Step 2 is embedded in the JSON report so every result is traceable back to the exact preprocessing run that produced it

### Step 4 — (Optional) XGBoost seed sensitivity study
 
```bash
python -m src.run_xg_boost_multiseed
```
 
Runs XGBoost over five fixed seeds and reports mean ± std for each metric, plus the RMSE ratio relative to the naive baseline. Results are written to `outputs/metrics/xgboost_multiseed_<run_id>.json/.csv`.
 
### Step 5 — Generate visualizations
 
```bash
python -m src.run_visualization
```
 
Reads the latest metric report and produces:
 
- **Per-ticker:** prediction overlays, residual plots, train/val/test split view
- **Cross-ticker:** grouped bar charts for RMSE, MAE, and MAPE; summary metrics table

Figures are saved to `outputs/visualizations/` as `.html` (interactive) and `.png` (requires `kaleido`).

### Full pipeline (single command)

Steps 2, 3, and 5 can be run in sequence with a single command:

```bash
python -m src.run
```

---

## Key Reproducibility Design Decisions

| Decision | How it works |
|---|---|
| **Single config file** | All settings live in `config/config.yaml` (no hidden defaults scattered across scripts) |
| **Global seed** | `project.seed` in the config is applied via `set_global_seed()` before every model is trained |
| **Deterministic PyTorch** | `cudnn.deterministic = True`, `benchmark = False`; DataLoader uses a seeded `torch.Generator` |
| **XGBoost determinism** | `random_state` is set explicitly; `n_jobs=1` avoids thread-order variation |
| **No data leakage** | `StandardScaler` is fitted on training data only, then applied to val and test |
| **Common date range** | All tickers are trimmed to the same overlapping window before any split is made |
| **First-difference target** | Models predict price change, not price level (avoids artificially high scores from tracking a slow trend) |
| **Timestamped outputs** | Each run gets a unique ID (`YYYYMMDD_HHMMSS`), so old results are never overwritten |
| **`preprocess_id` traceability** | The preprocessing run stamps a `preprocess_id` in `metadata.json`. This ID is copied into every metric report, so any result can be linked back to the exact data it was evaluated on |
| **Price-space metrics** | RMSE, MAE, and MAPE are computed on reconstructed prices, not on raw differences |
| **Variance reporting** | The multi-seed XGBoost script reports mean ± std across five seeds, not just the best result |
| **Single-threaded PyTorch on CPU** | `torch.set_num_threads(1)` is called inside `fit()` for LSTM and GRU. It eliminates floating-point non-determinism from parallel CPU operations |
| **Pinned dependencies** | `requirements.txt` locks exact versions for all packages |

---

## Requirements 

All dependencies are pinned in `requirements.txt`. Install them with:
 
```bash
pip install -r requirements.txt
```

---

## Thesis Context

This pipeline is the practical component of a Bachelor's Thesis in Computer Science and Engineering at University of Seville.

The central concern of the thesis is methodological. Without a reproducible setup, any claim that one model outperforms another is hard to trust. Small differences in splits, seeds, or preprocessing can easily change the outcome. The pipeline is designed so that every design choice is documented, every experiment can be rerun exactly, and any performance difference can be attributed to the model rather than to how it was tested.