# Reproducible Benchmarking of ML and DL Models for Financial Time Series Forecasting

The pipeline covers the full forecasting workflow: raw price data is downloaded from Yahoo Finance, converted into a supervised learning format using sliding windows of first-differenced prices, and fed into five models. Naive (random-walk baseline), Linear Regression, XGBoost, LSTM, and GRU are all trained and evaluated under identical conditions on each configured asset, trimmed to their overlapping date range before any split is made. The central design goal is fair comparison and full reproducibility:

- fixed seeds
- identical data splits
- no data leakage
- pinned dependencies

Every run produces timestamped output files so results are always traceable. A Flask + React web interface lets non-technical users browse existing results, trigger new runs, and inspect run history without touching the command line.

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
│   │   ├── lstm.py                   # LSTM (configurable layers) with internal y-scaler and early stopping
│   │   └── gru.py                    # GRU (configurable layers) with internal y-scaler and early stopping
│   ├── utils/
│   │   ├── config.py                 # Loads config/config.yaml
│   │   └── reproducibility.py        # set_global_seed(): seeds random, PyTorch, cuDNN, MPS
│   ├── visualization/
│   │   └── plots.py                  # Plotly figures: predictions, residuals, splits, metrics table, timing benchmark
│   ├── benchmark_timing.py           # Wall-clock training and inference timing benchmark for all five models
│   ├── run.py                        # Full pipeline orchestrator: preprocess → train → visualize
│   ├── run_models.py                 # Trains all five models and writes metric reports
│   ├── run_multiseed.py              # Multi-seed stability study for XGBoost, LSTM, and GRU
│   └── run_visualization.py          # Plots from the latest metric report, timing benchmark chart and multiseed charts
├── web/
│   ├── backend/
│   │   ├── app.py                    # Flask API server (port 5050)
│   │   ├── jobs.py                   # Background job manager (threading.Thread)
│   │   └── requirements_web.txt      # Flask, flask-cors
│   └── frontend/
│       ├── index.html                # Vite HTML entry point
│       ├── package.json
│       ├── vite.config.js            # /api proxy → :5050 during development
│       └── src/                      # React 18 + Vite 5 source
│           ├── App.jsx               # Root component with React Router routes
│           ├── index.css             # Global styles
│           ├── main.jsx              # React DOM entry point
│           ├── components/
│           │   ├── MetricsTable.jsx  # Tabular metrics display
│           │   ├── PlotFrame.jsx     # iframe wrapper for Plotly HTML charts
│           │   ├── PlotViewer.jsx    # Multi-chart plot viewer
│           │   └── StatusPanel.jsx   # Job status: step progress and log
│           └── pages/
│               ├── Dashboard.jsx     # Dashboard page
│               ├── History.jsx       # Run history page
│               └── RunPipeline.jsx   # Run Pipeline form and job status
├── requirements.txt                  # Pinned dependencies
└── README.md
```

---

## Requirements & Installation

### Pipeline (Python 3.9)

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

### Web Application (Node.js)

| Requirement | Notes |
|---|---|
| Python 3.9 venv | The project venv (`.venv`) already has all pipeline dependencies. Install web extras below. |
| Node.js ≥ 18 | Required for the Vite build step and dev server only. Not needed to run the backend in production. |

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
| `project.device` | `cpu` | Execution device passed to PyTorch models |
| `split.train_ratio` | `0.70` | Fraction of windowed samples used for training |
| `split.val_ratio` | `0.15` | Fraction used for validation (and early stopping) |
| `split.test_ratio` | `0.15` | Fraction held out for final evaluation |
| `metrics` | `["rmse", "mae", "mape", "directional_accuracy"]` | Metrics computed for every model and ticker |

---

## Pipeline Usage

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

- Per ticker: prediction overlays, residual plots, and a train/val/test split view
- Cross-ticker: grouped bar charts for each metric, and a summary metrics table
- Timing benchmark: side-by-side bar charts of training time and per-instance inference time, produced if `outputs/metrics/timing_latest.csv` is present (i.e. after running the timing benchmark step below)
- Multi-seed charts: grouped bar charts of mean ± 1 std per metric, RMSE/naive RMSE ratio bars, and a per-seed RMSE ratio strip plot, produced automatically if a `multiseed_*.json` is present in `outputs/metrics/` (i.e. after running the multi-seed stability study); saved to `outputs/visualizations/multiseed/`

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
- Measures training time: wall-clock duration of the full `fit()` call using `time.perf_counter()`, repeated 5 times per model; reports mean ± std (ddof=1) in seconds
- Measures inference time per instance: wall-clock duration of the full `predict()` call divided by the number of test samples, repeated 100 times per model; reports mean ± std (ddof=1) in milliseconds
- stdout is suppressed during timed `fit()` and `predict()` calls to prevent LSTM and GRU epoch logs from adding I/O overhead to the wall-clock measurement
- Writes `outputs/metrics/timing_<run_id>.csv` (timestamped archive) and `outputs/metrics/timing_latest.csv` (stable reference, always overwritten); re-running Step 3 afterwards produces `outputs/visualizations/timing_benchmark.html / .png`

---

## Web Application

The frontend is a React SPA with three pages:

- Dashboard: shows the most recent run's metadata and Plotly figures, read directly from `outputs/`
- Run Pipeline: starts a background pipeline run; the form is pre-filled from current config defaults. The web app always runs the full pipeline including the download step. There is no need to run `python -m src.data.download` separately before using the web interface.
- History: lists all past runs newest first; each row displays `run_id`, `created_at`, tickers, models included, `has_timing`, `has_multiseed`, `start`, `end`, `seed`, `window_size`, and `split_ratios`; runs that predate the parameter fields show `—` for absent values

### Building for production and serving via Flask

```bash
# Step 1 — install the Flask backend dependencies (first time only)
pip install -r web/backend/requirements_web.txt

# Step 2 — build the React app (run once, or after any frontend change)
cd web/frontend
npm install      # first time only
npm run build

# Step 3 — start Flask (from the repository root)
cd ../..         # back to repository root
source .venv/bin/activate
python web/backend/app.py
```

The build outputs to `web/frontend-dist/`.  
Flask serves `web/frontend-dist/index.html` for all non-API routes and `web/frontend-dist/assets/*` for the hashed JS/CSS bundles.

Open `http://127.0.0.1:5050` in your browser.

### API reference

All endpoints are prefixed with `/api/`.

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/results/latest` | Metadata + Plotly figure JSON for the most recent run |
| `GET` | `/api/results/<run_id>` | Metadata + Plotly figure JSON for a specific historical run |
| `GET` | `/api/metrics-table/latest` | Flat HTML metrics table for the most recent run |
| `GET` | `/api/metrics-table/<run_id>` | Flat HTML metrics table for a specific historical run |
| `GET` | `/api/viz/<path>` | Serve a pre-rendered `.html` visualization file |
| `GET` | `/api/runs` | List of all past runs, newest first |
| `POST` | `/api/run` | Start a background pipeline run |
| `POST` | `/api/cancel` | Cancel the currently running or queued job |
| `GET` | `/api/status/<job_id>` | Status, step, and log output for a running or completed job |
| `GET` | `/api/status/active` | Status of the most recently created job, regardless of its `job_id` |
| `GET` | `/api/config/defaults` | Current config values used to pre-fill the Run Pipeline form |
| `DELETE` | `/api/runs/<run_id>` | Delete a run and all its associated output files |
| `DELETE` | `/api/runs` | Bulk-delete runs; body: `{"run_ids": ["id1", "id2"]}` |

#### POST /api/run — request body

```json
{
  "tickers": ["AAPL", "MSFT"],
  "start":   "2015-01-09",
  "end":     "2025-01-10",
  "models":  ["naive_zero", "linear_regression", "xgboost", "lstm", "gru"]
}
```

#### GET /api/status/\<job_id\> — response shape

```json
{
  "status":       "queued | running | done | error | cancelled",
  "step":         3,
  "step_name":    "Training models",
  "steps_plan":   ["Downloading data", "Preprocessing", "Training models", "Generating visualizations", "Finalizing"],
  "log_lines":    ["Downloading AAPL...", "Done AAPL", "..."],
  "error":        null,
  "models_run_id": null
}
```

Steps and their `step_name` strings, in order:

| Step | `step_name` | When present |
|---|---|---|
| 0 | `Queued` | Always |
| 1 | `Downloading data` | Always |
| 2 | `Preprocessing` | Always |
| 3 | `Training models` | Always |
| 4 | `Running timing benchmark` | Only if `run_timing=true` |
| 5 | `Running multi-seed study` | Only if `run_multiseed=true` |
| 6 | `Generating visualizations` | Always |
| 7 | `Finalizing` | Always |

Steps 4 and 5 are skipped when the corresponding options are not selected; the step numbers remain fixed so a job that omits both optional steps jumps from step 3 directly to step 6.

`steps_plan` lists only the step names that will actually execute for this job (no gaps).  
`models_run_id` is `null` until step 3 completes, then holds the `YYYYMMDD_HHMMSS` timestamp of the metric report produced by that run.

`log_lines` captures both stdout and stderr from each pipeline step; yfinance download messages and PyTorch warnings are included alongside normal pipeline output.

**Cancellation behaviour.**  
Clicking Cancel applies an optimistic update immediately. The UI shows the cancelled state without waiting for the backend to finish the active training step. The backend always completes the current step before honouring the cancellation (no partial model files are written mid-epoch); the cancelled state is stored in `sessionStorage` and restored on page navigation until the backend confirms the final `cancelled` status.

#### GET /api/runs — response shape

Each entry in the returned array:

```json
{
  "run_id":        "20260521_181352",
  "created_at":    "2026-05-21T18:13:52",
  "tickers":       ["AAPL", "MSFT"],
  "models":        ["naive_zero", "linear_regression", "xgboost", "lstm", "gru"],
  "model_count":   5,
  "has_timing":    false,
  "has_multiseed": false,
  "start":         "2015-01-09",
  "end":           "2025-01-10",
  "seed":          42,
  "window_size":   30,
  "split_ratios":  {"train": 0.70, "val": 0.15, "test": 0.15}
}
```

`start`, `end`, `seed`, `window_size`, and `split_ratios` are read from `models_{run_id}.json` with `.get()` fallbacks; older run files that predate these fields return `null` / `{}` without error.

#### DELETE /api/runs/\<run_id\> — deleted files

Deleting a run removes all output files associated with that `run_id`:

- `outputs/metrics/models_{run_id}.json` and `models_{run_id}.csv`
- `outputs/visualizations/**/*_{run_id}.html` and `*_{run_id}.png`
- `outputs/predictions/**/*_{run_id}.npy`

The following are **not** deleted. They are shared pipeline artifacts that persist across runs and carry no `run_id` association:

- `data/raw/`, `data/processed/`, `models/`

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

Naive is excluded from Directional Accuracy: the model always predicts zero price change, so its predicted direction is always sign(0) = 0, which never matches an actual up (+1) or down (−1) move, making the DA score uninformative for this baseline. In the JSON output the `directional_accuracy` field for `naive_zero` is stored as `null`; in the metrics table HTML it is displayed as `N/A`.

---

## Reproducibility

Identical inputs always produce identical outputs. `project.seed = 42` is passed to `set_global_seed()` immediately before every individual model `fit()` call, ensuring each model trains from an identical RNG state regardless of how many models or tickers have been processed before it. `set_global_seed()` seeds:

- Python's `random`
- PyTorch (`manual_seed`, `cuda.manual_seed_all`, `mps.manual_seed`)
- cuDNN (`deterministic = True`, `benchmark = False`)

NumPy is intentionally not seeded because no model uses `np.random.*` for stochastic operations.

Per-model controls address architecture-specific sources of non-determinism. XGBoost sets `random_state` explicitly and uses `n_jobs=1` to eliminate thread-order variation. LSTM and GRU each:

- call `set_global_seed()` at the start of `fit()`
- use a seeded `torch.Generator` in the DataLoader to fix shuffle order
- call `torch.set_num_threads(1)` to eliminate floating-point non-determinism from parallel CPU operations

The `StandardScaler` for input features is fitted on training data only and applied to val and test without refitting; LSTM and GRU have an additional internal scaler for the target variable, also fitted on training labels only. All tickers are restricted to the same overlapping date window before any split is made, so split boundaries are identical across assets. Each preprocessing run stamps a `preprocess_id` in `metadata.json`; this ID is embedded in every metric report both at the JSON root (top-level `preprocess_id` key) and inside each per-ticker result object, linking any result back to the exact data run that produced it. `requirements.txt` locks exact versions for all packages; `.python-version` pins Python 3.9 for pyenv. During the timing benchmark, stdout is suppressed during every timed `fit()` and `predict()` call so that LSTM and GRU epoch-log I/O does not inflate wall-clock measurements; the same seed and hyperparameters from `config/config.yaml` are used, so timing results are reproducible under identical hardware and software conditions.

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
│   ├── <ticker>_y_test_diff_<run_id>.npy           # Ground-truth differences
│   ├── <ticker>_y_test_price_<run_id>.npy          # Ground-truth reconstructed prices
│   ├── <ticker>_<model>_y_pred_diff_<run_id>.npy   # Model predictions in diff space
│   └── <ticker>_<model>_y_pred_price_<run_id>.npy  # Model predictions in price space
└── visualizations/
    ├── <ticker>/
    │   ├── predictions.html / .png   # Prediction overlays on the test set
    │   ├── residuals.html / .png     # Residual plots per model
    │   └── split.html / .png         # Full price series with train/val/test split marked
    ├── metrics_RMSE.html / .png      # Cross-ticker grouped bar chart
    ├── metrics_MAE.html / .png
    ├── metrics_MAPE.html / .png
    ├── metrics_Directional_Accuracy.html / .png
    ├── metrics_table.html            # Summary table of all metrics across all tickers and models
    ├── timing_benchmark.html / .png  # Side-by-side bar charts of training time and per-instance inference time
    └── multiseed/                    # Produced when a multiseed_*.json is present
        ├── multiseed_metrics_RMSE.html / .png
        ├── multiseed_metrics_MAE.html / .png
        ├── multiseed_metrics_MAPE.html / .png
        ├── multiseed_metrics_Directional_Accuracy.html / .png  # Naive excluded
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

`<run_id>` is a `YYYYMMDD_HHMMSS` timestamp. Timestamped output files (`models_{run_id}.json`, `predictions/{ticker}_*_{run_id}.npy`, etc.) are never overwritten. Two categories of files are intentionally overwritten on each run: `timing_latest.csv` (always points to the most recent timing benchmark run) and all `*_latest.html` / `*_latest.png` visualization aliases (always point to the most recent visualization run, serving as stable dashboard pointers).

`models_{run_id}.json` includes six traceability fields in addition to per-ticker results:

- `preprocess_id`: timestamp of the preprocessing run that produced the data
- `start`: data start date from config
- `end`: data end date from config
- `seed`: global random seed
- `window_size`: lookback window length
- `split_ratios`: train/val/test fractions as a nested object

`preprocess_id` is also embedded per-ticker inside each ticker's result object.

---

## Design Scope

The pipeline uses a single fixed chronological split for train, val, and test. Every model sees the same data in the same order, and the test set is never touched during training or model selection. Walk-forward or expanding-window validation is not implemented. The fixed split keeps the comparison controlled and ensures that differences in metric values can be attributed to the models, not to which subset of data they happened to see.

Each model receives only a window of past price differences for a single asset, so performance differences reflect model architecture rather than feature engineering choices.

The forecast horizon is fixed at 1. Multi-step forecasting is not implemented; the `features.horizon` parameter must remain set to `1`.

GPU execution is architecturally in place: tensors are moved via `.to(device)` and `project.device` accepts `cpu` or `cuda`. The pipeline has only been tested on CPU and the web interface only allows CPU execution.

## Operational Notes

Timing measurements for Naive and Linear Regression are noise-dominated. Both models complete training and inference in under 1 µs, which is shorter than what `time.perf_counter()` can reliably resolve under OS scheduling jitter. The reported values are lower bounds on algorithmic cost, not precise timings. Measurements for XGBoost (tens of milliseconds) and for LSTM and GRU (seconds) are in a range where wall-clock timing is reliable.

If the Flask server is interrupted while a pipeline run is in progress, the temporary config file `config/config_<job_id>.yaml` may remain on disk because the cleanup step never ran. Delete it manually before starting a new run:

```bash
rm config/config_*.yaml
```

Past results (metric JSON files, visualization HTML files) are always on disk and are unaffected by a server restart.

The job manager accepts only one pipeline run at a time. A second `POST /api/run` while a run is already in progress returns HTTP 409.
