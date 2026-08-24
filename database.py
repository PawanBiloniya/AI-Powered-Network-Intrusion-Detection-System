"""
database.py
==========================================================
SQLAlchemy ORM models and database initialization utilities
for the AI-Powered Network Intrusion Detection System.

Tables implemented (per project specification):
    1. Users
    2. UploadedFiles
    3. TrainingLogs
    4. ModelMetrics   (child of TrainingLogs -- stores the metric
                        suite for every trained model so multiple
                        models can be compared per training run)
    5. Predictions
    6. Reports

This module exposes a single `db` SQLAlchemy instance that is
bound to the Flask app in app.py via `db.init_app(app)`, plus a
`init_db(app)` convenience function that creates all tables and
seeds a default administrator account.
==========================================================
"""

import json
import logging
from datetime import datetime

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

from config import Config

# ----------------------------------------------------------------
# Single shared SQLAlchemy instance (Flask application-factory
# friendly: it is created without an app and bound later).
# ----------------------------------------------------------------
db = SQLAlchemy()

logger = logging.getLogger(__name__)


# ==================================================================
# MODEL: Users
# ==================================================================
class User(UserMixin, db.Model):
    """
    Represents an application user (administrator or security
    analyst) who can log in to the dashboard.
    """

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=True)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), nullable=False, default="analyst")  # admin | analyst
    is_active_flag = db.Column(db.Boolean, default=True, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    last_login = db.Column(db.DateTime, nullable=True)

    # Relationships
    uploaded_files = db.relationship(
        "UploadedFile", backref="uploader", lazy=True, cascade="all, delete-orphan"
    )
    predictions = db.relationship(
        "Prediction", backref="user", lazy=True, cascade="all, delete-orphan"
    )
    reports = db.relationship(
        "Report", backref="generator", lazy=True, cascade="all, delete-orphan"
    )

    def set_password(self, raw_password: str) -> None:
        """Hashes and stores the given plaintext password."""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """Verifies a plaintext password against the stored hash."""
        return check_password_hash(self.password_hash, raw_password)

    @property
    def is_active(self):
        # Overrides UserMixin.is_active to respect the soft-disable flag.
        return self.is_active_flag

    def is_admin(self) -> bool:
        return self.role == "admin"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "role": self.role,
            "is_active": self.is_active_flag,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "last_login": self.last_login.isoformat() if self.last_login else None,
        }

    def __repr__(self):
        return f"<User {self.username} ({self.role})>"


# ==================================================================
# MODEL: UploadedFiles
# ==================================================================
class UploadedFile(db.Model):
    """
    Tracks every dataset file uploaded through the Upload Dataset
    module, including validation status and row counts.
    """

    __tablename__ = "uploaded_files"

    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    filepath = db.Column(db.String(500), nullable=False)
    dataset_type = db.Column(db.String(50), nullable=False)  # CICIoT2022 / CICIoT2023 / CICIoT2024 / CICIoT2025 / custom
    file_size_bytes = db.Column(db.Integer, nullable=True)
    row_count = db.Column(db.Integer, nullable=True)
    column_count = db.Column(db.Integer, nullable=True)
    status = db.Column(db.String(20), default="uploaded", nullable=False)
    # status values: uploaded | validated | invalid | processed

    error_message = db.Column(db.Text, nullable=True)
    uploaded_by_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "dataset_type": self.dataset_type,
            "file_size_bytes": self.file_size_bytes,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "status": self.status,
            "uploaded_at": self.uploaded_at.isoformat() if self.uploaded_at else None,
        }

    def __repr__(self):
        return f"<UploadedFile {self.filename} ({self.dataset_type})>"


# ==================================================================
# MODEL: TrainingLogs
# ==================================================================
class TrainingLog(db.Model):
    """
    Records one training run of one model architecture, including
    hyperparameters and timing. Linked to a single ModelMetrics
    row that stores the resulting evaluation scores.
    """

    __tablename__ = "training_logs"

    id = db.Column(db.Integer, primary_key=True)
    model_key = db.Column(db.String(50), nullable=False)       # e.g. "transformer_xgboost"
    model_display_name = db.Column(db.String(100), nullable=False)
    dataset_version = db.Column(db.String(100), nullable=True)  # e.g. hash/id of processed dataset used
    hyperparameters = db.Column(db.Text, nullable=True)          # JSON-encoded dict
    started_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    completed_at = db.Column(db.DateTime, nullable=True)
    training_time_sec = db.Column(db.Float, nullable=True)
    status = db.Column(db.String(20), default="running", nullable=False)
    # status values: running | completed | failed

    error_message = db.Column(db.Text, nullable=True)
    triggered_by_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    # Relationships
    metrics = db.relationship(
        "ModelMetric", backref="training_log", uselist=False, cascade="all, delete-orphan"
    )

    def set_hyperparameters(self, params: dict) -> None:
        self.hyperparameters = json.dumps(params)

    def get_hyperparameters(self) -> dict:
        return json.loads(self.hyperparameters) if self.hyperparameters else {}

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "model_key": self.model_key,
            "model_display_name": self.model_display_name,
            "hyperparameters": self.get_hyperparameters(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "training_time_sec": self.training_time_sec,
            "status": self.status,
        }

    def __repr__(self):
        return f"<TrainingLog {self.model_key} [{self.status}]>"


# ==================================================================
# MODEL: ModelMetrics
# ==================================================================
class ModelMetric(db.Model):
    """
    Stores the full evaluation metric suite for a given training
    run so the Model Comparison page can rank every architecture.
    """

    __tablename__ = "model_metrics"

    id = db.Column(db.Integer, primary_key=True)
    training_log_id = db.Column(
        db.Integer, db.ForeignKey("training_logs.id"), nullable=False
    )

    accuracy = db.Column(db.Float, nullable=True)
    precision_score = db.Column(db.Float, nullable=True)
    recall_score = db.Column(db.Float, nullable=True)
    f1_score = db.Column(db.Float, nullable=True)
    roc_auc = db.Column(db.Float, nullable=True)
    confusion_matrix = db.Column(db.Text, nullable=True)   # JSON-encoded 2D list
    prediction_time_ms = db.Column(db.Float, nullable=True)
    is_best_model = db.Column(db.Boolean, default=False, nullable=False)
    evaluated_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def set_confusion_matrix(self, matrix) -> None:
        self.confusion_matrix = json.dumps(matrix)

    def get_confusion_matrix(self):
        return json.loads(self.confusion_matrix) if self.confusion_matrix else None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "training_log_id": self.training_log_id,
            "accuracy": self.accuracy,
            "precision": self.precision_score,
            "recall": self.recall_score,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "confusion_matrix": self.get_confusion_matrix(),
            "prediction_time_ms": self.prediction_time_ms,
            "is_best_model": self.is_best_model,
        }

    def __repr__(self):
        return f"<ModelMetric train_log={self.training_log_id} f1={self.f1_score}>"


# ==================================================================
# MODEL: Predictions
# ==================================================================
class Prediction(db.Model):
    """
    Stores every classification made through the Predict Attack
    module, whether from a manual form entry or a batch file.
    """

    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)

    input_source = db.Column(db.String(20), nullable=False, default="manual")  # manual | batch_file
    source_filename = db.Column(db.String(255), nullable=True)

    input_features = db.Column(db.Text, nullable=True)   # JSON-encoded feature vector
    predicted_class = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=True)
    model_used = db.Column(db.String(50), nullable=False)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def set_input_features(self, features: dict) -> None:
        self.input_features = json.dumps(features)

    def get_input_features(self) -> dict:
        return json.loads(self.input_features) if self.input_features else {}

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "input_source": self.input_source,
            "source_filename": self.source_filename,
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "model_used": self.model_used,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<Prediction {self.predicted_class} ({self.confidence})>"


# ==================================================================
# MODEL: Reports
# ==================================================================
class Report(db.Model):
    """
    Tracks generated report artifacts (PDF/Excel/CSV) so they can
    be listed and re-downloaded from the Reports page.
    """

    __tablename__ = "reports"

    id = db.Column(db.Integer, primary_key=True)
    report_type = db.Column(db.String(20), nullable=False)  # PDF | Excel | CSV
    report_category = db.Column(db.String(50), nullable=False)
    # category values: prediction | training | performance

    filename = db.Column(db.String(255), nullable=False)
    filepath = db.Column(db.String(500), nullable=False)
    generated_by_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    generated_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    related_ids = db.Column(db.Text, nullable=True)  # JSON list of related Prediction/TrainingLog ids

    def set_related_ids(self, ids: list) -> None:
        self.related_ids = json.dumps(ids)

    def get_related_ids(self) -> list:
        return json.loads(self.related_ids) if self.related_ids else []

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "report_type": self.report_type,
            "report_category": self.report_category,
            "filename": self.filename,
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
        }

    def __repr__(self):
        return f"<Report {self.filename} ({self.report_type})>"


# ==================================================================
# Database initialization helpers
# ==================================================================
def init_db(app) -> None:
    """
    Binds the shared `db` instance to the given Flask app, creates
    all tables if they do not exist yet, and seeds a default
    administrator account so the system is usable immediately
    after a fresh install.

    Called once from the application factory in app.py:
        db_instance = init_db(flask_app)
    """
    db.init_app(app)
    with app.app_context():
        db.create_all()
        _seed_default_admin()
    logger.info("Database initialized at %s", Config.SQLALCHEMY_DATABASE_URI)


def _seed_default_admin() -> None:
    """
    Creates a default administrator account on first run, using
    credentials from Config (overridable via environment
    variables ADMIN_USERNAME / ADMIN_PASSWORD).
    """
    existing_admin = User.query.filter_by(
        username=Config.DEFAULT_ADMIN_USERNAME
    ).first()

    if existing_admin is None:
        admin = User(
            username=Config.DEFAULT_ADMIN_USERNAME,
            email="admin@ai-ids.local",
            role=Config.DEFAULT_ADMIN_ROLE,
            is_active_flag=True,
        )
        admin.set_password(Config.DEFAULT_ADMIN_PASSWORD)
        db.session.add(admin)
        db.session.commit()
        logger.info(
            "Seeded default admin account: username='%s'",
            Config.DEFAULT_ADMIN_USERNAME,
        )


def reset_db(app) -> None:
    """
    Drops and recreates every table. Intended for development /
    testing use only -- never call this against a production DB.
    """
    with app.app_context():
        db.drop_all()
        db.create_all()
        _seed_default_admin()
    logger.warning("Database has been reset (all data dropped and recreated).")


# ==================================================================
# Standalone execution: allows `python database.py` to initialize
# the SQLite file directly without running the full Flask app --
# useful for the very first project setup step.
# ==================================================================
if __name__ == "__main__":
    from flask import Flask

    bootstrap_app = Flask(__name__)
    bootstrap_app.config.from_object(Config)
    Config.init_app(bootstrap_app)

    init_db(bootstrap_app)
    print("[OK] Database created at:", Config.DB_PATH)
    print("[OK] Default admin user  :", Config.DEFAULT_ADMIN_USERNAME)
    print("[OK] Default admin pass  :", Config.DEFAULT_ADMIN_PASSWORD)
    print("[!] Change the default admin password immediately after first login.")
