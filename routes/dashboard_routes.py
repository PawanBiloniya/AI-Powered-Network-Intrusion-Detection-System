"""
routes/dashboard_routes.py
==========================================================
Dashboard Module.

Serves the main dashboard page plus a single summary JSON API
that the Phase 5/6 frontend (Chart.js) consumes to render the
KPI cards, pie/bar charts, and recent-predictions feed described
in the project spec.
==========================================================
"""

import json
import os

from flask import Blueprint, render_template, jsonify
from flask_login import login_required
from sqlalchemy import func

from config import Config
from database import db, Prediction, UploadedFile, TrainingLog
from utils.logger import get_logger

logger = get_logger(__name__)

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
@login_required
def root():
    from flask import redirect, url_for
    return redirect(url_for("dashboard.index"))


@dashboard_bp.route("/dashboard")
@login_required
def index():
    return render_template("dashboard.html")


def _load_best_model_metadata():
    metadata_path = os.path.join(
        Config.SAVED_MODELS_DIR,
        "best_model",
        "metadata.json",
    )

    if not os.path.exists(metadata_path):
        return None

    with open(metadata_path, "r") as f:
        return json.load(f)


# ✅ CHANGED HERE
@dashboard_bp.route("/api/dashboard/summary")
@login_required
def summary():

    total_predictions = (
        db.session.query(func.count(Prediction.id)).scalar() or 0
    )

    total_uploads = (
        db.session.query(func.count(UploadedFile.id)).scalar() or 0
    )

    total_training_runs = (
        db.session.query(func.count(TrainingLog.id)).scalar() or 0
    )

    class_distribution_rows = (
        db.session.query(
            Prediction.predicted_class,
            func.count(Prediction.id)
        )
        .group_by(Prediction.predicted_class)
        .all()
    )

    class_distribution = {
        label: count
        for label, count in class_distribution_rows
    }

    recent = (
        Prediction.query
        .order_by(Prediction.created_at.desc())
        .limit(10)
        .all()
    )

    return jsonify(
        {
            "total_predictions": total_predictions,
            "total_uploads": total_uploads,
            "total_training_runs": total_training_runs,
            "attack_class_distribution": class_distribution,
            "best_model": _load_best_model_metadata(),
            "recent_predictions": [
                p.to_dict() for p in recent
            ],
            "attack_classes": Config.ATTACK_CLASSES,
            "supported_datasets": Config.SUPPORTED_DATASETS,
        }
    )