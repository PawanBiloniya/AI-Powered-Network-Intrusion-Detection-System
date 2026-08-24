from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
import pandas as pd

from config import Config
from database import db, Prediction
from predict import PredictionPipeline
from utils.decorators import api_login_required
from utils.logger import get_logger

logger = get_logger(__name__)

predict_bp = Blueprint("predict", __name__)

_pipeline = None


def get_pipeline(
    dataset_name: str | None = None,
    artifact_dir: str | None = None
):
    global _pipeline

    resolved_dataset = (dataset_name or "ciciot2025").lower()

    if resolved_dataset == "ciciot2022":
        resolved_artifact_dir = artifact_dir or Config.PROCESSED_2022_ARTIFACTS_DIR
    elif resolved_dataset == "ciciot2023":
        resolved_artifact_dir = artifact_dir or Config.PROCESSED_2023_ARTIFACTS_DIR
    elif resolved_dataset == "ciciot2024":
        resolved_artifact_dir = artifact_dir or Config.PROCESSED_2024_ARTIFACTS_DIR
    elif resolved_dataset == "ciciot2025":
        resolved_artifact_dir = artifact_dir or Config.PROCESSED_2025_ARTIFACTS_DIR
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    if (
        _pipeline is None
        or _pipeline.dataset_name != resolved_dataset
        or _pipeline.artifact_dir != resolved_artifact_dir
    ):
        _pipeline = PredictionPipeline(
            dataset_name=resolved_dataset,
            artifact_dir=resolved_artifact_dir,
        )

        _pipeline.load(
            dataset_name=resolved_dataset,
            artifact_dir=resolved_artifact_dir,
        )

        logger.info("Serving predictions with dataset: %s", resolved_dataset)
        logger.info("Selected prediction model: %s", _pipeline.model_display_name)

    return _pipeline


@predict_bp.route("/predict")
@login_required
def index():
    return render_template(
        "predict.html",
        feature_columns=Config.ALL_UNIFIED_FEATURE_COLUMNS,
        numeric_columns=Config.UNIFIED_NUMERIC_COLUMNS,
        categorical_columns=Config.UNIFIED_CATEGORICAL_COLUMNS,
        binary_columns=Config.UNIFIED_BINARY_COLUMNS,
    )


@predict_bp.route("/api/predict", methods=["POST"])
@api_login_required
def predict_single():
    try:
        data = request.get_json(silent=True)

        if data is None:
            data = request.form.to_dict()

        if not data:
            return jsonify({"error": "No prediction data received."}), 400

        requested_dataset = (
            (data.get("dataset") or "ciciot2025")
            .strip()
            .lower()
        )

        valid_datasets = {
            "ciciot2022",
            "ciciot2023",
            "ciciot2024",
            "ciciot2025",
        }

        if requested_dataset not in valid_datasets:
            requested_dataset = "ciciot2025"

        if requested_dataset == "ciciot2022":
            artifact_dir = Config.PROCESSED_2022_ARTIFACTS_DIR
        elif requested_dataset == "ciciot2023":
            artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        elif requested_dataset == "ciciot2024":
            artifact_dir = Config.PROCESSED_2024_ARTIFACTS_DIR
        else:
            artifact_dir = Config.PROCESSED_2025_ARTIFACTS_DIR

        raw_input = {
            key: value
            for key, value in data.items()
            if key != "dataset"
        }

        pipeline = get_pipeline(
            dataset_name=requested_dataset,
            artifact_dir=artifact_dir,
        )

        result = pipeline.predict_single(raw_input)

        record = Prediction(
            user_id=current_user.id,
            input_source="single_form",
            source_filename=None,
            predicted_class=result["predicted_class"],
            confidence=float(result["confidence"]),
            model_used=result["model_used"],
        )

        db.session.add(record)
        db.session.commit()

        logger.info(
            "Single prediction saved: class=%s confidence=%s model=%s user_id=%s",
            result["predicted_class"],
            result["confidence"],
            result["model_used"],
            current_user.id,
        )

        return jsonify({
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "model_used": result["model_used"],
            "message": "Prediction completed and saved successfully."
        })

    except Exception as exc:
        db.session.rollback()
        logger.exception("Single prediction failed")
        return jsonify({"error": str(exc)}), 500


@predict_bp.route("/api/predict/batch", methods=["POST"])
@api_login_required
def predict_batch():

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Only CSV files are allowed."}), 400

    try:
        df = pd.read_csv(file)

        if df.empty:
            return jsonify({"error": "CSV file is empty."}), 400

        requested_dataset = (
            (request.form.get("dataset") or request.args.get("dataset") or "ciciot2025")
            .strip()
            .lower()
        )

        valid_datasets = {
            "ciciot2022",
            "ciciot2023",
            "ciciot2024",
            "ciciot2025",
        }

        if requested_dataset not in valid_datasets:
            requested_dataset = "ciciot2025"

        if requested_dataset == "ciciot2023":
            artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        elif requested_dataset == "ciciot2022":
            artifact_dir = Config.PROCESSED_2022_ARTIFACTS_DIR
        elif requested_dataset == "ciciot2024":
            artifact_dir = Config.PROCESSED_2024_ARTIFACTS_DIR
        else:
            artifact_dir = Config.PROCESSED_2025_ARTIFACTS_DIR

        pipeline = get_pipeline(
            dataset_name=requested_dataset,
            artifact_dir=artifact_dir
        )

        result_df = pipeline.predict_batch(df)
        safe_filename = secure_filename(file.filename)

        for _, row in result_df.iterrows():
            record = Prediction(
                user_id=current_user.id,
                input_source="batch_file",
                source_filename=safe_filename,
                predicted_class=row["predicted_class"],
                confidence=float(row["confidence"]),
                model_used=row["model_used"],
            )
            db.session.add(record)

        db.session.commit()

        logger.info(
            "Batch predictions saved: rows=%s user_id=%s",
            len(result_df),
            current_user.id,
        )

        return jsonify({
            "rows_processed": len(result_df),
            "class_distribution": result_df["predicted_class"].value_counts().to_dict(),
            "message": "Batch prediction completed successfully."
        })

    except Exception as exc:
        db.session.rollback()
        logger.exception("Batch prediction failed")
        return jsonify({"error": str(exc)}), 500