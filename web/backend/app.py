"""
Flask backend for the forecasting pipeline web interface.
"""

import os
import sys
import glob
import json

# Path setup — must happen before any src.* import
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

# jobs.py lives next to app.py
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# Flask app
from flask import Flask, jsonify, request, send_from_directory, abort
from flask_cors import CORS
import jobs as job_manager

app = Flask(__name__)

CORS(app, resources={r"/api/*": {"origins": "*"}})

VIZ_DIR = os.path.join(ROOT, "outputs", "visualizations")
METRICS_DIR = os.path.join(ROOT, "outputs", "metrics")

METRIC_DISPLAY = {
    "rmse": "RMSE",
    "mae": "MAE",
    "mape": "MAPE",
    "directional_accuracy": "Directional_Accuracy",
}

# Must be kept in sync manually if models are added to the pipeline.
ALL_MODELS = ["naive_zero", "linear_regression", "xgboost", "lstm", "gru"]

def _latest_models_json():
    candidates = sorted(glob.glob(os.path.join(METRICS_DIR, "models_*.json")))
    return candidates[-1] if candidates else None


def _build_metric_figs(json_data):
    """
    Return {metric_key: plotly_fig_dict} with one cross-ticker bar chart per metric in cfg['metrics'].
    """
    from src.visualization.plots import plot_metrics_comparison
    from src.evaluation.metrics import DIFF_SPACE_METRICS
    from src.utils.config import load_config

    cfg = load_config()
    metric_names = cfg["metrics"]
    tickers = list(json_data["tickers"].keys())

    metrics_for_bar = {m: {} for m in metric_names}
    for ticker in tickers:
        for model_name, model_data in json_data["tickers"][ticker]["models"].items():
            for m in metric_names:
                if m in model_data:
                    metrics_for_bar[m].setdefault(ticker, {})[model_name] = model_data[m]

    result = {}
    for m in metric_names:
        label = METRIC_DISPLAY.get(m, m)
        bar_data = metrics_for_bar[m]
        if m in DIFF_SPACE_METRICS:
            bar_data = {
                t: {k: v for k, v in ms.items() if k != "naive_zero"}
                for t, ms in bar_data.items()
            }
        fig = plot_metrics_comparison(bar_data, label)
        result[m] = json.loads(fig.to_json())

    return result


def _results_payload(run_id, data, *, viz_suffix=None):
    """
    Build the standard results response dict used by both /api/results/latest and /api/results/<run_id>.
    """
    import csv, re as _re

    latest_path = _latest_models_json()
    latest_run_id = (
        os.path.basename(latest_path).replace("models_", "").replace(".json", "")
        if latest_path else None
    )
    is_latest = (run_id == latest_run_id)

    if viz_suffix is None:
        viz_suffix = "latest" if is_latest else run_id

    # Timing shadow file written by the job thread after benchmark_timing runs.
    timing_shadow = os.path.join(METRICS_DIR, f"timing_{run_id}.csv")
    has_timing = os.path.isfile(timing_shadow)
    timing_chart = None
    if has_timing:
        try:
            with open(timing_shadow, newline="") as fh:
                row = next(csv.DictReader(fh), None)
                if row and "run_id" in row:
                    t_id = row["run_id"].strip()
                    if _re.fullmatch(r"\d{8}_\d{6}", t_id):
                        timing_chart = t_id
        except OSError:
            pass

    # Multiseed shadow file written by the job thread after run_multiseed runs.
    multiseed_shadow = os.path.join(METRICS_DIR, f"multiseed_{run_id}.json")
    has_multiseed = os.path.isfile(multiseed_shadow)
    multiseed_chart_suffix = None
    if has_multiseed:
        try:
            with open(multiseed_shadow) as fh:
                ms = json.load(fh)
                ms_id = ms.get("run_id", "").strip()
                if _re.fullmatch(r"\d{8}_\d{6}", ms_id):
                    multiseed_chart_suffix = ms_id
        except (OSError, json.JSONDecodeError):
            pass

    payload = {
        "run_id": run_id,
        "created_at": data.get("created_at", ""),
        "tickers": list(data["tickers"].keys()),
        "is_latest": is_latest,
        "viz_suffix": viz_suffix,
        "has_timing": has_timing,
        "has_multiseed": has_multiseed,
        "metric_figs": _build_metric_figs(data),
    }
    
    if has_timing:
        payload["timing_chart"] = timing_chart
    if has_multiseed:
        payload["multiseed_chart_suffix"] = multiseed_chart_suffix
    return payload

# Endpoints
@app.route("/api/results/latest")
def results_latest():
    """
    Return metadata and Plotly figure JSON for the most recent run.
    """
    path = _latest_models_json()
    if path is None:
        return jsonify({"error": "No results found. Run the pipeline first."}), 404

    run_id = os.path.basename(path).replace("models_", "").replace(".json", "")
    # Prevents a malformed or truncated output file from propagating as an HTML 500 to the frontend.
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, KeyError, TypeError):
        return jsonify({"error": "Output file is malformed or incomplete. Re-run the pipeline to regenerate."}), 500

    return jsonify(_results_payload(run_id, data, viz_suffix="latest"))


@app.route("/api/results/<run_id>")
def results_by_run_id(run_id):
    """
    Return metadata and Plotly figure JSON for a specific historical run.
    """
    import re
    if not re.fullmatch(r"\d{8}_\d{6}", run_id):
        abort(404)

    path = os.path.join(METRICS_DIR, f"models_{run_id}.json")
    if not os.path.isfile(path):
        return jsonify({"error": f"Run {run_id!r} not found."}), 404

    # Prevents a malformed or truncated output file from propagating as an HTML 500 to the frontend.
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, KeyError, TypeError):
        return jsonify({"error": "Output file is malformed or incomplete. Re-run the pipeline to regenerate."}), 500

    return jsonify(_results_payload(run_id, data, viz_suffix=run_id))



# Metrics table endpoints
_METRIC_KEYS = ["rmse", "mae", "mape", "directional_accuracy"]


def _metrics_table_payload(run_id, path):
    """
    Read models_{run_id}.json and return a flat list of rows suitable for rendering as a plain HTML table.
    """
    # Prevents a malformed or truncated output file from propagating as an HTML 500 to the frontend.
    try:
        with open(path) as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, KeyError, TypeError):
        return jsonify({"error": "Output file is malformed or incomplete. Re-run the pipeline to regenerate."}), 500

    # Derive the metrics that really exist from the first model entry
    first_model_data = {}
    for t_data in data["tickers"].values():
        for m_data in t_data["models"].values():
            first_model_data = m_data
            break
        if first_model_data:
            break

    metrics = [k for k in _METRIC_KEYS if k in first_model_data]

    rows = []
    for ticker in sorted(data["tickers"].keys()):
        for model in sorted(data["tickers"][ticker]["models"].keys()):
            m = data["tickers"][ticker]["models"][model]
            row = {"ticker": ticker, "model": model}
            for k in metrics:
                val = m.get(k)
                # Store None for NaN / missing so JSON serialises cleanly
                if val is not None and val != val:  # NaN check
                    val = None
                row[k] = val
            rows.append(row)

    return jsonify({"run_id": run_id, "metrics": metrics, "rows": rows})


@app.route("/api/metrics-table/latest")
def metrics_table_latest():
    """
    Return table rows for the most recent run.
    """
    path = _latest_models_json()
    if path is None:
        return jsonify({"error": "No results found. Run the pipeline first."}), 404
    run_id = os.path.basename(path).replace("models_", "").replace(".json", "")
    return _metrics_table_payload(run_id, path)


@app.route("/api/metrics-table/<run_id>")
def metrics_table_by_run_id(run_id):
    """
    Return table rows for a specific historical run.
    """
    import re
    if not re.fullmatch(r"\d{8}_\d{6}", run_id):
        abort(404)
    path = os.path.join(METRICS_DIR, f"models_{run_id}.json")
    if not os.path.isfile(path):
        return jsonify({"error": f"Run {run_id!r} not found."}), 404
    return _metrics_table_payload(run_id, path)


@app.route("/api/viz/<path:filepath>")
def serve_viz(filepath):
    """
    Serve a single .html file from outputs/visualizations/
    """
    real_viz = os.path.realpath(VIZ_DIR)
    full = os.path.realpath(os.path.join(VIZ_DIR, filepath))

    if not full.startswith(real_viz + os.sep) and full != real_viz:
        abort(404)
    if not full.endswith(".html") or not os.path.isfile(full):
        abort(404)

    return send_from_directory(os.path.dirname(full), os.path.basename(full))


@app.route("/api/runs")
def list_runs():
    """
    Return a list of all past runs, newest first
    """
    candidates = sorted(
        glob.glob(os.path.join(METRICS_DIR, "models_*.json")), reverse=True
    )

    runs = []
    for path in candidates:
        run_id = os.path.basename(path).replace("models_", "").replace(".json", "")
        # Per-run presence check: only True if the optional step was executed
        has_timing = os.path.isfile(os.path.join(METRICS_DIR, f"timing_{run_id}.csv"))
        has_multiseed = os.path.isfile(os.path.join(METRICS_DIR, f"multiseed_{run_id}.json"))
        try:
            with open(path) as fh:
                d = json.load(fh)
            tickers = list(d.get("tickers", {}).keys())
            first_ticker = tickers[0] if tickers else None
            models = (
                list(d["tickers"][first_ticker]["models"].keys())
                if first_ticker else []
            )
            runs.append({
                "run_id": run_id,
                "created_at": d.get("created_at", ""),
                "tickers": tickers,
                "models": models,
                "model_count": len(models),
                "has_timing": has_timing,
                "has_multiseed": has_multiseed,
                # Older run files that predate these fields return None / {} without error.
                "start": d.get("start"),
                "end": d.get("end"),
                "seed": d.get("seed"),
                "window_size": d.get("window_size"),
                "split_ratios": d.get("split_ratios", {}),
            })
        except Exception:
            runs.append({
                "run_id": run_id,
                "created_at": "",
                "tickers": [],
                "models": [],
                "model_count": 0,
                "has_timing": has_timing,
                "has_multiseed": has_multiseed,
            })
    return jsonify(runs)

def _do_delete_run(run_id):
    """
    Collect and delete every output file that belongs to run_id
    """
    import csv
    from pathlib import Path

    outputs_root = Path(ROOT) / "outputs"
    outputs_resolved = outputs_root.resolve()

    to_delete: set[Path] = set()

    for f in outputs_root.rglob(f"*{run_id}*"):
        if not f.is_file() or "_latest." in f.name:
            continue
        try:
            f.resolve().relative_to(outputs_resolved)
            to_delete.add(f)
        except ValueError:
            pass

    # Recover actual benchmark run_id from timing shadow copy
    timing_shadow = Path(METRICS_DIR) / f"timing_{run_id}.csv"
    if timing_shadow.is_file():
        try:
            import re as _re
            with timing_shadow.open() as fh:
                reader = csv.DictReader(fh)
                row = next(iter(reader), None)
                if row and "run_id" in row:
                    t_id = row["run_id"].strip()
                    if _re.fullmatch(r"\d{8}_\d{6}", t_id) and t_id != run_id:
                        for f in outputs_root.rglob(f"*{t_id}*"):
                            if f.is_file() and "_latest." not in f.name:
                                try:
                                    f.resolve().relative_to(outputs_resolved)
                                    to_delete.add(f)
                                except ValueError:
                                    pass
        except (OSError, StopIteration, KeyError):
            pass

    # Recover actual benchmark run_id from multiseed shadow copy
    multiseed_shadow = Path(METRICS_DIR) / f"multiseed_{run_id}.json"
    if multiseed_shadow.is_file():
        try:
            import re as _re
            with multiseed_shadow.open() as fh:
                ms = json.load(fh)
                ms_id = ms.get("run_id", "").strip()
                if _re.fullmatch(r"\d{8}_\d{6}", ms_id) and ms_id != run_id:
                    for f in outputs_root.rglob(f"*{ms_id}*"):
                        if f.is_file() and "_latest." not in f.name:
                            try:
                                f.resolve().relative_to(outputs_resolved)
                                to_delete.add(f)
                            except ValueError:
                                pass
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    # Delete prediction .npy files for this run_id
    predictions_dir = Path(ROOT) / "outputs" / "predictions"
    if predictions_dir.is_dir():
        # Prediction arrays are run-scoped (identified by run_id suffix) and accumulate across runs if not explicitly deleted.
        for f in predictions_dir.glob(f"*_{run_id}.npy"):
            if f.is_file():
                try:
                    f.resolve().relative_to(outputs_resolved)
                    to_delete.add(f)
                except ValueError:
                    pass

    deleted = []
    for f in sorted(to_delete):
        try:
            f.unlink()
            deleted.append(str(f.relative_to(Path(ROOT))))
        except OSError:
            pass

    return deleted


def _refresh_latest_after_deletion(max_deleted_id):
    """
    Refresh *_latest.* aliases after one or more runs have been deleted.
    """
    import shutil

    remaining = sorted(
        os.path.basename(p).replace("models_", "").replace(".json", "")
        for p in glob.glob(os.path.join(METRICS_DIR, "models_*.json"))
    )

    if not remaining:
        for f in glob.glob(os.path.join(VIZ_DIR, "**", "*_latest.*"), recursive=True):
            if os.path.isfile(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
        return

    # _latest aliases track the most recent viz-producing run, not the lexicographic
    new_id = None
    for candidate in reversed(remaining):
        if glob.glob(os.path.join(VIZ_DIR, f"*_{candidate}.html")) or \
           glob.glob(os.path.join(VIZ_DIR, "**", f"*_{candidate}.html"), recursive=True):
            new_id = candidate
            break

    if new_id is None:
        # No surviving run has viz files, remove all _latest.* aliases.
        for f in glob.glob(os.path.join(VIZ_DIR, "**", "*_latest.*"), recursive=True):
            if os.path.isfile(f):
                try:
                    os.remove(f)
                except OSError:
                    pass
        return

    for ticker_dir in glob.glob(os.path.join(VIZ_DIR, "*")):
        if not os.path.isdir(ticker_dir):
            continue
        for chart in ("predictions", "residuals", "split"):
            for ext in ("html", "png"):
                src = os.path.join(ticker_dir, f"{chart}_{new_id}.{ext}")
                dst = os.path.join(ticker_dir, f"{chart}_latest.{ext}")
                if os.path.exists(src):
                    shutil.copy2(src, dst)
                elif os.path.exists(dst):
                    os.remove(dst)

    for label in ("RMSE", "MAE", "MAPE", "Directional_Accuracy"):
        for ext in ("html", "png"):
            src = os.path.join(VIZ_DIR, f"metrics_{label}_{new_id}.{ext}")
            dst = os.path.join(VIZ_DIR, f"metrics_{label}_latest.{ext}")
            if os.path.exists(src):
                shutil.copy2(src, dst)
            elif os.path.exists(dst):
                os.remove(dst)

    src = os.path.join(VIZ_DIR, f"metrics_table_{new_id}.html")
    dst = os.path.join(VIZ_DIR, "metrics_table_latest.html")
    if os.path.exists(src):
        shutil.copy2(src, dst)
    elif os.path.exists(dst):
        os.remove(dst)


@app.route("/api/runs/<run_id>", methods=["DELETE"])
def delete_run(run_id):
    """
    Delete all output files for a single run_id.
    """
    import re
    if not re.fullmatch(r"\d{8}_\d{6}", run_id):
        return jsonify({"error": "Invalid run_id format (expected YYYYMMDD_HHMMSS)"}), 400
    if not os.path.isfile(os.path.join(METRICS_DIR, f"models_{run_id}.json")):
        return jsonify({"error": f"Run {run_id!r} not found"}), 404

    deleted = _do_delete_run(run_id)
    _refresh_latest_after_deletion(run_id)
    return jsonify({"deleted_files": deleted}), 200


@app.route("/api/runs", methods=["DELETE"])
def bulk_delete_runs():
    """
    Delete output files for multiple runs in one request.
    """
    import re
    body = request.get_json(force=True) or {}
    run_ids = body.get("run_ids", [])

    if not isinstance(run_ids, list) or not run_ids:
        return jsonify({"error": "run_ids must be a non-empty list"}), 400

    deleted_ids = []
    failed = []

    for rid in run_ids:
        if not isinstance(rid, str) or not re.fullmatch(r"\d{8}_\d{6}", rid):
            failed.append({"run_id": rid, "error": "Invalid run_id format"})
            continue
        if not os.path.isfile(os.path.join(METRICS_DIR, f"models_{rid}.json")):
            failed.append({"run_id": rid, "error": "Not found"})
            continue
        _do_delete_run(rid)
        deleted_ids.append(rid)

    if deleted_ids:
        _refresh_latest_after_deletion(max(deleted_ids))

    return jsonify({"deleted": deleted_ids, "failed": failed}), 200


@app.route("/api/run", methods=["POST"])
def submit_run():
    """
    Start a background pipeline run.
    """
    body = request.get_json(force=True) or {}
    tickers = body.get("tickers", [])
    start = body.get("start", "").strip()
    end = body.get("end", "").strip()
    models = body.get("models", None)
    run_timing = bool(body.get("run_timing",    False))
    run_multiseed = bool(body.get("run_multiseed", False))

    if not tickers:
        return jsonify({"error": "At least one ticker is required."}), 400
    if not start or not end:
        return jsonify({"error": "start and end dates are required."}), 400
    if start >= end:
        return jsonify({"error": "start must be before end."}), 400

    # Models: if provided, must be a non-empty subset of ALL_MODELS
    if models is not None:
        bad = [m for m in models if m not in ALL_MODELS]
        if bad:
            return jsonify({"error": f"Unknown models: {bad}"}), 400
        if not models:
            return jsonify({"error": "At least one model must be selected."}), 400

    seed = None
    raw_seed = body.get("seed")
    if raw_seed is not None:
        try:
            seed = int(raw_seed)
        except (ValueError, TypeError):
            return jsonify({"error": "seed must be an integer."}), 400

    window_size = None
    raw_ws = body.get("window_size")
    if raw_ws is not None:
        try:
            window_size = int(raw_ws)
            if window_size < 5:
                return jsonify({"error": "window_size must be at least 5."}), 400
        except (ValueError, TypeError):
            return jsonify({"error": "window_size must be a positive integer."}), 400

    # Split ratios
    train_ratio = body.get("train_ratio")
    val_ratio = body.get("val_ratio")
    test_ratio = body.get("test_ratio")

    if any(r is not None for r in (train_ratio, val_ratio, test_ratio)):
        # All three must be provided together
        if not all(r is not None for r in (train_ratio, val_ratio, test_ratio)):
            return jsonify({"error": "Provide all three split ratios together."}), 400
        try:
            train_ratio = float(train_ratio)
            val_ratio = float(val_ratio)
            test_ratio = float(test_ratio)
        except (ValueError, TypeError):
            return jsonify({"error": "Split ratios must be numbers."}), 400
        ratio_sum = train_ratio + val_ratio + test_ratio
        if abs(ratio_sum - 1.0) > 1e-6:
            return jsonify({
                "error": f"Split ratios must sum to 1.0 (got {ratio_sum:.6f})."
            }), 400

    try:
        job_id = job_manager.start_job(
            tickers=tickers,
            start=start,
            end=end,
            models=models or None,
            seed=seed,
            window_size=window_size,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            run_timing=run_timing,
            run_multiseed=run_multiseed,
        )
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 409

    return jsonify({"job_id": job_id}), 202


@app.route("/api/status/<job_id>")
def job_status(job_id):
    """
    Return current status of a background job.
    """
    job = job_manager.get_job(job_id)
    if job is None:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/api/status/active")
def status_active():
    """
    Return the most recently created job's status snapshot, regardless of
    whether it is queued, running, done, cancelled, or errored.
    """
    result = job_manager.get_active_job()
    if result is None:
        return jsonify({"error": "No jobs found in this session"}), 404
    return jsonify(result)


@app.route("/api/cancel", methods=["POST"])
def cancel_job():
    """
    Request cancellation of the currently running or queued job.
    """
    found = job_manager.cancel_job()
    if not found:
        return jsonify({"error": "No running job found"}), 404
    return jsonify({"message": "Cancellation requested"}), 200


@app.route("/api/config/defaults")
def config_defaults():
    """
    Return config values the form should pre-fill, plus read-only metadata.
    """
    from src.utils.config import load_config
    cfg = load_config()

    python_version = "unknown"
    pv_path = os.path.join(ROOT, ".python-version")
    try:
        with open(pv_path) as fh:
            python_version = fh.read().strip()
    except OSError:
        pass

    return jsonify({
        # Editable
        "tickers": cfg["data"]["tickers"],
        "start": cfg["data"]["start"],
        "end": cfg["data"]["end"],
        "all_models": ALL_MODELS,
        "seed": cfg["project"]["seed"],
        "window_size": cfg["features"]["window_size"],
        "train_ratio": cfg["split"]["train_ratio"],
        "val_ratio": cfg["split"]["val_ratio"],
        "test_ratio": cfg["split"]["test_ratio"],
        # Read-only
        "horizon": cfg["features"]["horizon"],
        "device": cfg["project"]["device"],
        "price_field": cfg["data"]["price_field"],
        "python_version": python_version,
    })

# Production SPA serving
FRONTEND_DIST = os.path.join(ROOT, "web", "frontend-dist")

@app.route("/assets/<path:filename>")
def frontend_assets(filename):
    """Serve hashed JS/CSS bundles from the Vite build output."""
    return send_from_directory(os.path.join(FRONTEND_DIST, "assets"), filename)

@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_spa(path):
    """
    SPA catch-all: serve index.html for every non-API route so that
    react-router-dom can handle client-side navigation on hard refresh.
    """
    index = os.path.join(FRONTEND_DIST, "index.html")
    if not os.path.isfile(index):
        return (
            "Frontend not built. Run:  cd web/frontend && npm run build",
            404,
        )
    return send_from_directory(FRONTEND_DIST, "index.html")

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5050, use_reloader=False)
