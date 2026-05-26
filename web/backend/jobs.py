"""
Background job manager for pipeline runs.
"""

import os
import sys
import uuid
import threading
import traceback
from datetime import datetime

import yaml

_jobs: dict = {}
_lock = threading.Lock()


class _CancelledException(Exception):
    """
    Raised inside _run_job when a cancellation is requested.
    """

STEP_NAMES = {
    0: "Queued",
    1: "Downloading data",
    2: "Preprocessing",
    3: "Training models",
    4: "Running timing benchmark",
    5: "Running multi-seed study",
    6: "Generating visualizations",
    7: "Finalizing",
}


class _TeeWriter:
    """
    Forwards writes to both the original stdout and a log list.
    """

    def __init__(self, log_list, original):
        self._log = log_list
        self._orig = original
        self._buf = ""

    def write(self, s):
        self._orig.write(s)
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                with _lock:
                    self._log.append(line)

    def flush(self):
        self._orig.flush()


def _run_job(job_id: str, config_path: str, models, run_timing: bool, run_multiseed: bool):
    """
    Execute the full pipeline in the background thread started by start_job().
    """
    job = _jobs[job_id]
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    def _step(num: int, fn):
        # Check for cancellation BEFORE starting each step
        with _lock:
            if job.get("cancel_requested"):
                raise _CancelledException()
            job["step"] = num
            job["step_name"] = STEP_NAMES[num]
        sys.stdout = _TeeWriter(job["log_lines"], original_stdout)
        # stderr is also captured so yfinance download messages and PyTorch warnings appear in the job log
        sys.stderr = _TeeWriter(job["log_lines"], original_stderr)
        try:
            fn()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr

    try:
        with _lock:
            job["status"] = "running"

        # Lazy imports keep Flask startup fast and avoid importing heavy torch / xgboost at module level
        from src.data.download import download_data
        from src.data.preprocess import main as preprocess_main
        from src.run_models import main as models_main
        from src.run_visualization import main as viz_main
        import glob as _glob
        import shutil

        _step(1, lambda: download_data(config_path))
        _step(2, lambda: preprocess_main(config_path))
        _step(3, lambda: models_main(config_path, models=models))

        # Determine the run_id that models_main just produced so that optional steps can be linked to this exact run
        _models_files = sorted(
            _glob.glob(os.path.join("outputs", "metrics", "models_*.json"))
        )
        models_run_id = (
            os.path.basename(_models_files[-1])
            .replace("models_", "").replace(".json", "")
            if _models_files else None
        )
        # Store so the frontend can navigate directly to this run's dashboard
        if models_run_id:
            with _lock:
                job["models_run_id"] = models_run_id

        # Optional steps run before visualization so viz_main picks up their output
        if run_timing:
            from src.benchmark_timing import main as timing_main
            _step(4, lambda: timing_main(config_path))
            if models_run_id:
                timing_latest = os.path.join("outputs", "metrics", "timing_latest.csv")
                if os.path.exists(timing_latest):
                    shutil.copy2(
                        timing_latest,
                        os.path.join("outputs", "metrics", f"timing_{models_run_id}.csv"),
                    )

        if run_multiseed:
            from src.run_multiseed import main as multiseed_main
            _step(5, lambda: multiseed_main(config_path))
            if models_run_id:
                # Find the multiseed JSON that was just written
                _ms_candidates = sorted(
                    f for f in _glob.glob(
                        os.path.join("outputs", "metrics", "multiseed_*.json")
                    )
                    if os.path.basename(f) != f"multiseed_{models_run_id}.json"
                )
                if _ms_candidates:
                    src_json = _ms_candidates[-1]
                    shutil.copy2(
                        src_json,
                        os.path.join(
                            "outputs", "metrics", f"multiseed_{models_run_id}.json"
                        ),
                    )
                    src_csv = src_json.replace(".json", ".csv")
                    if os.path.exists(src_csv):
                        shutil.copy2(
                            src_csv,
                            os.path.join(
                                "outputs", "metrics", f"multiseed_{models_run_id}.csv"
                            ),
                        )

        _step(6, lambda: viz_main(config_path))

        with _lock:
            job["status"] = "done"
            job["step"] = 7
            job["step_name"] = STEP_NAMES[7]

    except _CancelledException:
        with _lock:
            job["status"] = "cancelled"
            job["step_name"] = "Cancelled"
    except Exception:
        with _lock:
            job["status"] = "error"
            job["error"] = traceback.format_exc()
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        if config_path != "config/config.yaml" and os.path.exists(config_path):
            try:
                os.remove(config_path)
            except OSError:
                pass


def start_job(
    tickers: list,
    start: str,
    end: str,
    models,
    window_size=None,
    train_ratio=None,
    val_ratio=None,
    test_ratio=None,
    seed=None,
    run_timing: bool = False,
    run_multiseed: bool = False,
) -> str:
    """
    Write a temporary config, queue a background thread, return job_id
    """
    with open("config/config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    cfg["data"]["tickers"] = tickers
    cfg["data"]["start"] = str(start)
    cfg["data"]["end"] = str(end)

    if seed is not None:
        cfg["project"]["seed"] = int(seed)
    if window_size is not None:
        cfg["features"]["window_size"] = int(window_size)
    if train_ratio is not None:
        cfg["split"]["train_ratio"] = float(train_ratio)
    if val_ratio is not None:
        cfg["split"]["val_ratio"] = float(val_ratio)
    if test_ratio is not None:
        cfg["split"]["test_ratio"] = float(test_ratio)

    # Build the ordered step plan for this specific job so the frontend can show exactly the steps that will execute
    steps_plan = [
        "Downloading data",
        "Preprocessing",
        "Training models",
    ]
    if run_timing:
        steps_plan.append("Running timing benchmark")
    if run_multiseed:
        steps_plan.append("Running multi-seed study")
    steps_plan.append("Generating visualizations")
    steps_plan.append("Finalizing")

    job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    job = {
        "status": "queued",
        "step": 0,
        "step_name": STEP_NAMES[0],
        "steps_plan": steps_plan,
        "log_lines": [],
        "error": None,
        "models_run_id": None,
        "cancel_requested": False,
    }

    # Guard check and registration in a single lock acquisition
    with _lock:
        for j in _jobs.values():
            if j["status"] in ("queued", "running"):
                raise RuntimeError("A pipeline run is already in progress.")
        _jobs[job_id] = job

    config_path = f"config/config_{job_id}.yaml"
    with open(config_path, "w") as fh:
        yaml.dump(cfg, fh, default_flow_style=False, allow_unicode=True)

    thread = threading.Thread(
        target=_run_job,
        args=(job_id, config_path, models, run_timing, run_multiseed),
        daemon=True,
    )
    try:
        thread.start()
    except Exception:
        if config_path != "config/config.yaml" and os.path.exists(config_path):
            os.remove(config_path)
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"] = "Failed to start pipeline thread."
        raise
    return job_id


def get_job(job_id: str):
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        return {
            "status": job["status"],
            "step": job["step"],
            "step_name": job["step_name"],
            "steps_plan": list(job["steps_plan"]),
            "log_lines": list(job["log_lines"]),
            "error": job["error"],
            "models_run_id": job.get("models_run_id"),
        }


def get_active_job():
    """
    Return a status snapshot for the most recently created job, or None if no jobs have ever been run in this server session.
    """
    with _lock:
        if not _jobs:
            return None
        latest_id = max(_jobs.keys())
        job = _jobs[latest_id]
        return {
            "job_id": latest_id,
            "status": job["status"],
            "step": job["step"],
            "step_name": job["step_name"],
            "steps_plan": list(job["steps_plan"]),
            "log_lines": list(job["log_lines"]),
            "error": job["error"],
            "models_run_id": job.get("models_run_id"),
        }


def cancel_job() -> bool:
    """
    Set cancel_requested on the currently running or queued job.
    """
    with _lock:
        for job in _jobs.values():
            if job["status"] in ("queued", "running"):
                job["cancel_requested"] = True
                return True
    return False


def any_running() -> bool:
    with _lock:
        return any(j["status"] in ("queued", "running") for j in _jobs.values())
