"""
routes/upload_routes.py
==========================================================
Dataset Upload Module.

Lets an analyst upload a raw CIC IoT CSV for one of the supported
real dataset years (2022/2023/2024/2025) into dataset/raw/, where
it becomes visible to the corresponding preprocessing pipeline on the
next run. Every upload is validated (extension, size) and tracked in
the `uploaded_files` table.
==========================================================
"""

import os

import pandas as pd
from flask import Blueprint, render_template, request, jsonify
from flask_login import login_required, current_user

from config import Config
from database import db, UploadedFile
from utils.decorators import api_login_required
from utils.logger import get_logger
from utils.validators import allowed_dataset_file, safe_join_upload_path

logger = get_logger(__name__)

upload_bp = Blueprint("upload", __name__)


@upload_bp.route("/upload")
@login_required
def index():
    recent_uploads = UploadedFile.query.order_by(UploadedFile.uploaded_at.desc()).limit(20).all()
    return render_template(
        "upload.html",
        supported_datasets=Config.SUPPORTED_DATASETS,
        recent_uploads=recent_uploads,
    )


@upload_bp.route("/api/uploads", methods=["GET"])
@api_login_required
def list_uploads():
    files = UploadedFile.query.order_by(UploadedFile.uploaded_at.desc()).all()
    return jsonify([f.to_dict() for f in files])


@upload_bp.route("/api/uploads", methods=["POST"])
@api_login_required
def upload_dataset():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Expected form field 'file'."}), 400

    file = request.files["file"]
    dataset_type = request.form.get("dataset_type", "custom")

    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400
    if not allowed_dataset_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {sorted(Config.ALLOWED_DATASET_EXTENSIONS)}"
        }), 400

    try:
        destination = safe_join_upload_path(file.filename)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    file.save(destination)
    file_size = os.path.getsize(destination)

    record = UploadedFile(
        filename=os.path.basename(destination),
        filepath=destination,
        dataset_type=dataset_type,
        file_size_bytes=file_size,
        uploaded_by_id=current_user.id,
        status="uploaded",
    )

    # Best-effort row/column count + basic structural validation --
    # a file that isn't valid CSV is marked invalid but still kept
    # on disk (with the error recorded) so an analyst can inspect it.
    try:
        preview_df = pd.read_csv(destination, nrows=None)
        record.row_count = len(preview_df)
        record.column_count = preview_df.shape[1]
        record.status = "validated"
    except Exception as exc:
        record.status = "invalid"
        record.error_message = str(exc)
        logger.warning("Uploaded file failed CSV validation: %s (%s)", destination, exc)

    db.session.add(record)
    db.session.commit()

    logger.info(
        "Dataset uploaded: %s (%s, %d bytes, status=%s)",
        record.filename, dataset_type, file_size, record.status,
    )
    return jsonify(record.to_dict()), 201


@upload_bp.route("/api/uploads/<int:upload_id>", methods=["DELETE"])
@api_login_required
def delete_upload(upload_id):
    record = UploadedFile.query.get_or_404(upload_id)
    try:
        if os.path.exists(record.filepath):
            os.remove(record.filepath)
    except OSError as exc:
        logger.warning("Could not remove file %s: %s", record.filepath, exc)

    db.session.delete(record)
    db.session.commit()
    return jsonify({"deleted": True, "id": upload_id})
