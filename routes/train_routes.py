"""
routes/train_routes.py
==========================================================
Model Training Module.

Lets an admin/analyst trigger the Phase 2 preprocessing pipeline
and Phase 3 training orchestrator from the dashboard instead of
the command line. Training runs in a background thread (it can
take a while, especially with the deep hybrid models enabled) and
progress is exposed via a small in-memory status object polled by
the frontend.

Note: the in-memory status tracker is process-local and resets on
restart -- sufficient for a single-worker MCA project deployment.
A production multi-worker deployment would move this to a shared
store (e.g. the database, or Redis) instead.
==========================================================
"""

import threading
import time
from datetime import datetime, timezone

from flask import Blueprint, render_template, jsonify, request
from flask_login import login_required

from config import Config
from utils.decorators import api_login_required, admin_required
from utils.logger import get_logger

logger = get_logger(__name__)

train_bp = Blueprint("train", __name__)

# --------------------------------------------------------
# In-memory training status, shared across requests within this
# process. Guarded by a lock since preprocessing/training runs on
# a background thread while status-polling happens on the main
# request-handling threads.
# --------------------------------------------------------
_status_lock = threading.Lock()
_training_status = {
    "state": "idle",       # idle | running | completed | failed
    "started_at": None,
    "completed_at": None,
    "current_step": None,
    "error_message": None,
}


def _set_status(**kwargs):
    with _status_lock:
        _training_status.update(kwargs)


def _get_status() -> dict:
    with _status_lock:
        return dict(_training_status)


def _run_pipeline_in_background(skip_deep: bool):
    """Executed on a background thread by /api/train/run."""
    try:
        _set_status(
            state="running", started_at=datetime.now(timezone.utc).isoformat(),
            completed_at=None, current_step="preprocessing", error_message=None,
        )

        from preprocess import DataPreprocessor
        DataPreprocessor().run_full_pipeline()

        _set_status(current_step="training")
        from train_model import TrainingOrchestrator, DEEP_MODEL_KEYS

        model_keys = list(Config.MODEL_REGISTRY.keys())
        if skip_deep:
            model_keys = [k for k in model_keys if k not in DEEP_MODEL_KEYS]

        orchestrator = TrainingOrchestrator(model_keys=model_keys)
        orchestrator.run()

        _set_status(
            state="completed", completed_at=datetime.now(timezone.utc).isoformat(),
            current_step="done",
        )
        logger.info("Background training pipeline completed successfully.")

    except Exception as exc:
        logger.exception("Background training pipeline failed")
        _set_status(
            state="failed", completed_at=datetime.now(timezone.utc).isoformat(),
            error_message=str(exc),
        )


@train_bp.route("/train")
@login_required
def index():
    return render_template("train.html", model_registry=Config.MODEL_REGISTRY)


@train_bp.route("/api/train/run", methods=["POST"])
@admin_required
def run_training():
    status = _get_status()
    if status["state"] == "running":
        return jsonify({"error": "A training run is already in progress.", "status": status}), 409

    skip_deep = (request.get_json(silent=True) or {}).get("skip_deep", False)

    thread = threading.Thread(target=_run_pipeline_in_background, args=(skip_deep,), daemon=True)
    thread.start()
    # Give the background thread a brief moment to flip state to
    # "running" before responding, so an immediate status poll
    # reflects reality.
    time.sleep(0.05)

    return jsonify({"message": "Training started.", "status": _get_status()}), 202


@train_bp.route("/api/train/status")
@api_login_required
def training_status():
    return jsonify(_get_status())


@train_bp.route("/api/train/results")
@api_login_required
def training_results():
    import json
    import os

    report_path = os.path.join(Config.REPORTS_DIR, "model_comparison.json")
    if not os.path.exists(report_path):
        return jsonify({"error": "No training results available yet. Run training first."}), 404

    with open(report_path, "r") as f:
        return jsonify(json.load(f))
