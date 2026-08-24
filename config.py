"""
config.py
==========================================================
Central configuration module for the AI-Powered Network
Intrusion Detection System (AI_IDS).
All paths, secrets, dataset/model constants and per-environment
settings (Development / Testing / Production) are defined here.
Every other module in the project must import its configuration
from this file rather than hard-coding values, so the whole
application can be reconfigured from a single place.
==========================================================
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

# Load variables from a .env file if present (never commit real
# secrets to source control -- .env is listed in .gitignore).
load_dotenv()

# ----------------------------------------------------------------
# Base directory of the project (absolute path), used to build
# every other path in a platform-independent way.
# ----------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    """
    Base configuration shared by every environment.
    Environment-specific classes below override only what changes.
    """

    # ------------------------------------------------------------
    # Flask core settings
    # ------------------------------------------------------------
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")
    JSON_SORT_KEYS = False
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)

    # ------------------------------------------------------------
    # Database settings (SQLite by default)
    # ------------------------------------------------------------
    DB_NAME = "ai_ids.db"
    DB_PATH = os.path.join(BASE_DIR, DB_NAME)
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{DB_PATH}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "connect_args": {"check_same_thread": False}  # needed for SQLite + Flask threads
    }

    # ------------------------------------------------------------
    # Folder paths
    # ------------------------------------------------------------
    DATASET_DIR = os.path.join(BASE_DIR, "dataset")
    RAW_DATASET_DIR = os.path.join(DATASET_DIR, "raw")
    PROCESSED_DATASET_DIR = os.path.join(DATASET_DIR, "processed")
    PROCESSED_2022_DIR = os.path.join(PROCESSED_DATASET_DIR, "2022")
    PROCESSED_2022_ARTIFACTS_DIR = os.path.join(PROCESSED_2022_DIR, "artifacts")
    PROCESSED_2023_DIR = os.path.join(PROCESSED_DATASET_DIR, "2023")
    PROCESSED_2023_ARTIFACTS_DIR = os.path.join(PROCESSED_2023_DIR, "artifacts")
    PROCESSED_2024_DIR = os.path.join(PROCESSED_DATASET_DIR, "2024")
    PROCESSED_2024_ARTIFACTS_DIR = os.path.join(PROCESSED_2024_DIR, "artifacts")
    PROCESSED_2025_DIR = os.path.join(PROCESSED_DATASET_DIR, "2025")
    PROCESSED_2025_ARTIFACTS_DIR = os.path.join(PROCESSED_2025_DIR, "artifacts")

    MODELS_DIR = os.path.join(BASE_DIR, "models")
    SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

    # Where fitted encoders / scalers / feature-selection artifacts
    # from the preprocessing pipeline (Phase 2) are persisted, so
    # the exact same transforms can be replayed at inference time.
    PREPROCESSING_ARTIFACTS_DIR = os.path.join(SAVED_MODELS_DIR, "preprocessing")

    REPORTS_DIR = os.path.join(BASE_DIR, "reports")
    LOGS_DIR = os.path.join(BASE_DIR, "logs")

    STATIC_DIR = os.path.join(BASE_DIR, "static")
    TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")

    # ------------------------------------------------------------
    # File upload settings
    # ------------------------------------------------------------
    UPLOAD_FOLDER = RAW_DATASET_DIR
    ALLOWED_DATASET_EXTENSIONS = {"csv", "txt", "xlsx"}
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024 * 1024  # 5 GB max upload size

    # ------------------------------------------------------------
    # Supported source datasets
    # ------------------------------------------------------------
    SUPPORTED_DATASETS = [
        "CICIoT2022",
        "CICIoT2023",
        "CICIoT2024",
        "CICIoT2025",
    ]

    # Year metadata for the supported real-world CIC IoT datasets.
    DATASET_YEAR_MAP = {
        "CICIoT2022": 2022,
        "CICIoT2023": 2023,
        "CICIoT2024": 2024,
        "CICIoT2025": 2025,
    }

    # ------------------------------------------------------------
    # Attack taxonomy
    # The unified label set every dataset gets mapped onto before
    # training, per the project requirements.
    # ------------------------------------------------------------
    ATTACK_CLASSES = [
        "Normal",
        "DoS",
        "DDoS",
        "Brute Force",
        "Port Scan",
        "Botnet",
        "Web Attack",
        "Unauthorized Access",
    ]

    # ------------------------------------------------------------
    # Attack class distribution used by the supported CIC IoT datasets
    # ------------------------------------------------------------
    ATTACK_CLASS_WEIGHTS = {
        "Normal": 0.45,
        "DoS": 0.12,
        "DDoS": 0.10,
        "Brute Force": 0.08,
        "Port Scan": 0.10,
        "Botnet": 0.06,
        "Web Attack": 0.05,
        "Unauthorized Access": 0.04,
    }

    # ------------------------------------------------------------
    # Phase 2: Unified feature schema
    # Every supported dataset is mapped onto this common column set
    # during preprocessing so the model pipeline remains consistent.
    # ------------------------------------------------------------
    UNIFIED_NUMERIC_COLUMNS = [
        "duration",
        "src_bytes",
        "dst_bytes",
        "src_packets",
        "dst_packets",
        "src_pkt_rate",
        "dst_pkt_rate",
        "syn_count",
        "ack_count",
        "error_rate",
        "same_service_rate",
        "diff_service_rate",
        "num_failed_logins",
        "ttl_src",
        "ttl_dst",
    ]

    UNIFIED_CATEGORICAL_COLUMNS = [
        "protocol",
        "service",
        "state_flag",
    ]

    UNIFIED_BINARY_COLUMNS = [
        "logged_in",
        "is_host_login",
        "is_guest_login",
    ]

    UNIFIED_META_COLUMNS = [
        "source_dataset",
        "year",
    ]

    TARGET_COLUMN = "attack_category"

    ALL_UNIFIED_FEATURE_COLUMNS = (
        UNIFIED_NUMERIC_COLUMNS + UNIFIED_CATEGORICAL_COLUMNS + UNIFIED_BINARY_COLUMNS
    )

    # ------------------------------------------------------------
    # Phase 2: Feature engineering / selection
    # ------------------------------------------------------------
    SCALER_TYPE = "standard"          # "standard" | "minmax"
    FEATURE_SELECTION_METHOD = "mutual_info"  # "mutual_info" | "anova_f" | "rf_importance"
    NUM_FEATURES_TO_SELECT = 20        # top-K features kept after engineering

    # ------------------------------------------------------------
    # Machine Learning / Deep Learning settings
    # ------------------------------------------------------------
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    VALIDATION_SIZE = 0.1

    # Registry of all candidate models compared in Phase 3.
    # `module` / `class_name` are used for dynamic imports so the
    # training orchestrator does not need to hard-code each model.
    MODEL_REGISTRY = {
        "random_forest": {
            "display_name": "Random Forest",
            "module": "models.random_forest_model",
            "class_name": "RandomForestModel",
        },
        "xgboost": {
            "display_name": "XGBoost",
            "module": "models.xgboost_model",
            "class_name": "XGBoostModel",
        },
        "cnn_rf": {
            "display_name": "CNN + Random Forest",
            "module": "models.cnn_rf_model",
            "class_name": "CNNRandomForestModel",
        },
        "lstm_rf": {
            "display_name": "LSTM + Random Forest",
            "module": "models.lstm_rf_model",
            "class_name": "LSTMRandomForestModel",
        },
        "cnn_xgboost": {
            "display_name": "CNN + XGBoost",
            "module": "models.cnn_xgboost_model",
            "class_name": "CNNXGBoostModel",
        },
        "transformer_xgboost": {
            "display_name": "Transformer + XGBoost",
            "module": "models.transformer_xgboost_model",
            "class_name": "TransformerXGBoostModel",
            
        },
        "cnn_gru": {
            "display_name": "CNN + GRU + Random Forest",
            "module": "models.cnn_gru_model",
            "class_name": "CNNGRURandomForestModel",
        },
    }

    # Metric used to automatically pick the best model after
    # comparison (Phase 3). Must be one of the keys produced by
    # BaseModel.evaluate().
    BEST_MODEL_SELECTION_METRIC = "f1_score"

    # ------------------------------------------------------------
    # Authentication settings
    # ------------------------------------------------------------
    DEFAULT_ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
    DEFAULT_ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "Admin@12345")
    DEFAULT_ADMIN_ROLE = "admin"

    # ------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------
    LOG_FILE = os.path.join(LOGS_DIR, "app.log")
    LOG_LEVEL = "INFO"

    @staticmethod
    def init_app(app):
        """
        Hook called from the Flask app factory to perform any
        environment-independent runtime setup (creating folders
        that must exist before the app serves requests).
        """
        for directory in [
            Config.DATASET_DIR,
            Config.RAW_DATASET_DIR,
            Config.PROCESSED_DATASET_DIR,
            Config.PROCESSED_2022_DIR,
            Config.PROCESSED_2022_ARTIFACTS_DIR,
            Config.PROCESSED_2023_DIR,
            Config.PROCESSED_2023_ARTIFACTS_DIR,
            Config.SAVED_MODELS_DIR,
            Config.PREPROCESSING_ARTIFACTS_DIR,
            Config.REPORTS_DIR,
            Config.LOGS_DIR,
        ]:
            os.makedirs(directory, exist_ok=True)


class DevelopmentConfig(Config):
    """Configuration used for local development."""
    DEBUG = True
    ENV = "development"


class TestingConfig(Config):
    """Configuration used by the automated test-suite (Phase 7)."""
    TESTING = True
    DEBUG = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    WTF_CSRF_ENABLED = False


class ProductionConfig(Config):
    """Configuration used for production deployment."""
    DEBUG = False
    ENV = "production"

    @staticmethod
    def init_app(app):
        Config.init_app(app)
        # Fail fast if a real secret key has not been configured.
        if app.config["SECRET_KEY"] == "dev-secret-key-change-in-production":
            raise RuntimeError(
                "SECRET_KEY must be set via environment variable in production."
            )


# Map of config names -> classes, used by the Flask app factory
# (`create_app(config_name)`), e.g. create_app('production').
config_by_name = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}


def get_config():
    """
    Returns the configuration class matching the FLASK_ENV
    environment variable, defaulting to DevelopmentConfig.
    """
    env = os.environ.get("FLASK_ENV", "default")
    return config_by_name.get(env, DevelopmentConfig)
