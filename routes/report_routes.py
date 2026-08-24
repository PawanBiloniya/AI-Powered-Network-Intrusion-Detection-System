"""
routes/report_routes.py
==========================================================
Report Generation Module + Export Module.

The Reports page plus a listing API over the `reports` table, and
five working exports:
  - CSV export of prediction history            (Phase 4)
  - PDF prediction report (with chart)            \
  - Excel prediction report (with pivot + chart)   } Phase 6
  - PDF training report (accuracy/confusion matrix)/
  - PDF performance report (timing/latency)       /

Actual document generation lives in utils/report_generators.py --
this module only gathers data from the database/JSON reports,
delegates to the generators, and registers the result in the
`reports` table.
==========================================================
"""

import csv
import io
import json
import os
from datetime import datetime, timezone

from flask import Blueprint, render_template, jsonify, request, send_file
from flask_login import login_required, current_user

from config import Config
from database import db, Report, Prediction
from utils.decorators import api_login_required
from utils.logger import get_logger
from utils.report_generators import (
    generate_prediction_pdf,
    generate_prediction_excel,
    generate_training_report_pdf,
    generate_performance_report_pdf,
)

logger = get_logger(__name__)

report_bp = Blueprint("report", __name__)


@report_bp.route("/reports")
@login_required
def index():
    reports = Report.query.order_by(Report.generated_at.desc()).limit(50).all()
    return render_template("reports.html", reports=reports)


@report_bp.route("/api/reports")
@api_login_required
def list_reports():
    reports = Report.query.order_by(Report.generated_at.desc()).all()
    return jsonify([r.to_dict() for r in reports])


def _filtered_predictions(filters: dict):
    query = Prediction.query
    if filters.get("predicted_class"):
        query = query.filter(Prediction.predicted_class == filters["predicted_class"])
    return query.order_by(Prediction.created_at.desc()).all()


def _register_report(report_type: str, category: str, filename: str, filepath: str, related_ids=None) -> Report:
    record = Report(
        report_type=report_type, report_category=category,
        filename=filename, filepath=filepath, generated_by_id=current_user.id,
    )
    if related_ids is not None:
        record.set_related_ids(related_ids)
    db.session.add(record)
    db.session.commit()
    return record


def _load_comparison_report() -> dict:
    rows = []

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
        path = os.path.join(Config.REPORTS_DIR, report_name)
        if not os.path.exists(path):
            continue
        with open(path, "r") as f:
            payload = json.load(f)
        for result in payload.get("results", []):
            if result.get("status") != "completed":
                continue
            rows.append({
                "YEAR": year,
                "MODEL": result.get("display_name") or result.get("model_key") or "Unknown",
                "ACCURACY": float(result.get("accuracy")),
                "PRECISION": float(result.get("precision")),
                "RECALL": float(result.get("recall")),
                "F1": float(result.get("f1_score")),
                "ROC-AUC": float(result.get("roc_auc")),
            })

    if not rows:
        return None
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "results": rows}


@report_bp.route("/api/reports/export/csv", methods=["POST"])
@api_login_required
def export_predictions_csv():
    """
    Generates a CSV export of prediction history (optionally
    filtered by predicted_class via JSON body) and registers it in
    the `reports` table.
    """
    filters = request.get_json(silent=True) or {}
    predictions = _filtered_predictions(filters)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["id", "predicted_class", "confidence", "model_used", "input_source", "created_at"])
    for p in predictions:
        writer.writerow([p.id, p.predicted_class, p.confidence, p.model_used, p.input_source, p.created_at])

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"prediction_report_{timestamp}.csv"
    filepath = os.path.join(Config.REPORTS_DIR, filename)
    with open(filepath, "w", newline="") as f:
        f.write(buffer.getvalue())

    _register_report("CSV", "prediction", filename, filepath, [p.id for p in predictions])
    logger.info("Generated CSV prediction report: %s (%d rows)", filename, len(predictions))

    return send_file(filepath, as_attachment=True, download_name=filename, mimetype="text/csv")


@report_bp.route("/api/reports/export/pdf", methods=["POST"])
@api_login_required
def export_predictions_pdf():
    """Generates a formatted PDF prediction report (summary chart + table)."""
    filters = request.get_json(silent=True) or {}
    predictions = _filtered_predictions(filters)
    prediction_dicts = [p.to_dict() for p in predictions]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"prediction_report_{timestamp}.pdf"
    filepath = os.path.join(Config.REPORTS_DIR, filename)

    generate_prediction_pdf(prediction_dicts, filepath, filters=filters)
    _register_report("PDF", "prediction", filename, filepath, [p.id for p in predictions])
    logger.info("Generated PDF prediction report: %s (%d rows)", filename, len(predictions))

    return send_file(filepath, as_attachment=True, download_name=filename, mimetype="application/pdf")


@report_bp.route("/api/reports/export/excel", methods=["POST"])
@api_login_required
def export_predictions_excel():
    """Generates a formatted Excel prediction report (data sheet + summary pivot + pie chart)."""
    filters = request.get_json(silent=True) or {}
    predictions = _filtered_predictions(filters)
    prediction_dicts = [p.to_dict() for p in predictions]

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"prediction_report_{timestamp}.xlsx"
    filepath = os.path.join(Config.REPORTS_DIR, filename)

    generate_prediction_excel(prediction_dicts, filepath)
    _register_report("Excel", "prediction", filename, filepath, [p.id for p in predictions])
    logger.info("Generated Excel prediction report: %s (%d rows)", filename, len(predictions))

    return send_file(
        filepath, as_attachment=True, download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@report_bp.route("/api/reports/export/training", methods=["POST"])
@api_login_required
def export_training_report():
    """Generates a PDF training report from the latest model_comparison.json."""
    comparison_report = _load_comparison_report()
    if comparison_report is None:
        return jsonify({"error": "No training results available yet. Run training first."}), 404

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"training_report_{timestamp}.pdf"
    filepath = os.path.join(Config.REPORTS_DIR, filename)

    generate_training_report_pdf(comparison_report, filepath)
    _register_report("PDF", "training", filename, filepath)
    logger.info("Generated training report: %s", filename)

    return send_file(filepath, as_attachment=True, download_name=filename, mimetype="application/pdf")


@report_bp.route("/api/reports/export/performance", methods=["POST"])
@api_login_required
def export_performance_report():
    """Generates a PDF performance/timing report from the latest model_comparison.json."""
    comparison_report = _load_comparison_report()
    if comparison_report is None:
        return jsonify({"error": "No training results available yet. Run training first."}), 404

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"performance_report_{timestamp}.pdf"
    filepath = os.path.join(Config.REPORTS_DIR, filename)

    generate_performance_report_pdf(comparison_report, filepath)
    _register_report("PDF", "performance", filename, filepath)
    logger.info("Generated performance report: %s", filename)

    return send_file(filepath, as_attachment=True, download_name=filename, mimetype="application/pdf")


@report_bp.route("/api/reports/<int:report_id>/download")
@api_login_required
def download_report(report_id):
    """Re-downloads a previously generated report from the `reports` table."""
    record = Report.query.get_or_404(report_id)
    if not os.path.exists(record.filepath):
        return jsonify({"error": "The report file is no longer available on disk."}), 404

    mime_map = {"CSV": "text/csv", "PDF": "application/pdf",
                "Excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
    return send_file(
        record.filepath, as_attachment=True, download_name=record.filename,
        mimetype=mime_map.get(record.report_type, "application/octet-stream"),
    )
