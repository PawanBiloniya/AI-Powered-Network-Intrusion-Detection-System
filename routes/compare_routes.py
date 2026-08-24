"""
routes/compare_routes.py
==========================================================
Model Comparison Module.

Serves the Model Comparison page plus a JSON API returning the
latest reports/model_comparison.json written by train_model.py --
per-model Accuracy/Precision/Recall/F1/ROC-AUC/timing plus which
model was auto-selected as best.
==========================================================
"""

import json
import os
from datetime import datetime, timezone

from flask import Blueprint, render_template, jsonify
from flask_login import login_required

from config import Config
from utils.decorators import api_login_required

compare_bp = Blueprint("compare", __name__)


def _build_combined_comparison_report():
    """Combine the preserved 2023 best-model metadata with the year-specific 2024/2025 reports."""
    rows = []

    # 2023: use the persisted best-model metadata, not a regenerated training report.
    metadata_path = os.path.join(Config.SAVED_MODELS_DIR, "best_model_2023", "metadata.json")
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        metrics = metadata.get("metrics") or metadata
        if metrics.get("status") == "completed" or all(k in metrics for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc")):
            rows.append({
                "YEAR": "2023",
                "MODEL": metadata.get("display_name") or metrics.get("display_name") or "Random Forest",
                "ACCURACY": float(metrics.get("accuracy")),
                "PRECISION": float(metrics.get("precision")),
                "RECALL": float(metrics.get("recall")),
                "F1": float(metrics.get("f1_score")),
                "ROC-AUC": float(metrics.get("roc_auc")),
            })

    for year, report_name in (("2024", "model_comparison_2024.json"), ("2025", "model_comparison_2025.json")):
        report_path = os.path.join(Config.REPORTS_DIR, report_name)
        if not os.path.exists(report_path):
            continue
        with open(report_path, "r") as f:
            payload = json.load(f)
        for result in payload.get("results", []):
            if result.get("status") != "completed":
                continue
            metrics = result
            rows.append({
                "YEAR": year,
                "MODEL": result.get("display_name") or result.get("model_key") or "Unknown",
                "ACCURACY": float(metrics.get("accuracy")),
                "PRECISION": float(metrics.get("precision")),
                "RECALL": float(metrics.get("recall")),
                "F1": float(metrics.get("f1_score")),
                "ROC-AUC": float(metrics.get("roc_auc")),
            })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "best_model": None,
        "results": rows,
    }


@compare_bp.route("/compare")
@login_required
def index():
    return render_template("compare.html")


@compare_bp.route("/api/compare")
@api_login_required
def compare_data():
    report = _build_combined_comparison_report()
    if not report["results"]:
        return jsonify({"error": "No comparison report available yet. Run training first."}), 404
    return jsonify(report)
