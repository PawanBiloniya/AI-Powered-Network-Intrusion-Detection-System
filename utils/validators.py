"""
utils/validators.py
==========================================================
Shared input validation helpers used by the upload and predict
route modules. Kept dependency-free (no Flask imports) so they
can also be unit tested in isolation.
==========================================================
"""

import os

from config import Config


def allowed_dataset_file(filename: str) -> bool:
    """True if `filename` has one of the accepted dataset extensions."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in Config.ALLOWED_DATASET_EXTENSIONS


def safe_join_upload_path(filename: str) -> str:
    """
    Builds a path inside Config.UPLOAD_FOLDER for `filename`,
    guarding against path traversal (e.g. "../../etc/passwd").
    """
    from werkzeug.utils import secure_filename

    safe_name = secure_filename(filename)
    if not safe_name:
        raise ValueError("Invalid filename.")
    return os.path.join(Config.UPLOAD_FOLDER, safe_name)


def validate_manual_prediction_input(data: dict) -> tuple[bool, list]:
    """
    Validates a manual "Predict Attack" form submission against the
    unified base schema. Returns (is_valid, list_of_error_messages).
    Numeric fields must parse as numbers if present; categorical
    fields, if present, are not strictly validated against a fixed
    vocabulary here since predict.py's pipeline gracefully maps any
    unseen category to a fallback -- this keeps the form forgiving
    for a manual analyst entry while still catching outright type
    errors (e.g. someone typing "abc" into a numeric field).
    """
    errors = []

    for field in Config.UNIFIED_NUMERIC_COLUMNS + Config.UNIFIED_BINARY_COLUMNS:
        if field in data and data[field] not in (None, ""):
            try:
                float(data[field])
            except (TypeError, ValueError):
                errors.append(f"Field '{field}' must be numeric.")

    if not any(field in data and data[field] not in (None, "") for field in Config.ALL_UNIFIED_FEATURE_COLUMNS):
        errors.append("At least one traffic feature must be provided.")

    return (len(errors) == 0, errors)


def validate_batch_dataframe_columns(columns) -> tuple[bool, list]:
    """
    Validates that an uploaded batch-prediction CSV has at least
    some overlap with the unified base schema, so obviously wrong
    files (e.g. a spreadsheet of employee records) are rejected
    early with a clear message instead of silently predicting
    garbage from an all-defaults row.
    """
    overlap = set(columns) & set(Config.ALL_UNIFIED_FEATURE_COLUMNS)
    if not overlap:
        return False, [
            "None of the expected traffic feature columns were found. "
            f"Expected at least one of: {Config.ALL_UNIFIED_FEATURE_COLUMNS}"
        ]
    return True, []
