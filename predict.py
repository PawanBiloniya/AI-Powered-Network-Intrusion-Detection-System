"""
predict.py
==========================================================
Prediction Module + Attack Detection Module.

Loads the auto-selected best model (saved_models/best_model/) plus
every fitted Phase 2 preprocessing artifact (label encoders, target
encoder, scaler, feature selector) and exposes a single
`PredictionPipeline` that takes RAW, human-entered or uploaded
traffic records -- using the same unified base schema produced by
preprocess.py's dataset mapping step -- and reproduces the exact
same clean -> engineer -> encode -> scale -> select transform
chain used during training, before handing the final feature
vector to the model.

This is what the Flask "Predict Attack" routes (Phase 4) call for
both manual single-record predictions and CSV batch predictions.
==========================================================
"""

import importlib
import json
import os

import numpy as np
import pandas as pd

from config import Config
from feature_engineering import FeatureEngineer
from preprocess import DataPreprocessor
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_NUMERIC_VALUE = 0.0
DEFAULT_CATEGORICAL = {"protocol": "tcp", "service": "other", "state_flag": "SF"}
DEFAULT_BINARY_VALUE = 0


class PredictionPipeline:
    """
    Loads the best trained model + preprocessing artifacts once,
    then serves fast single-record or batch predictions.
    """

    def __init__(self, dataset_name: str = "ciciot2023", artifact_dir: str | None = None):
        self.dataset_name = (dataset_name or "ciciot2023").lower()
        if self.dataset_name == "ciciot2022":
            default_artifact_dir = Config.PROCESSED_2022_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2023":
            default_artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2024":
            default_artifact_dir = Config.PROCESSED_2024_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2025":
            default_artifact_dir = Config.PROCESSED_2025_ARTIFACTS_DIR
        else:
            default_artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        self.artifact_dir = artifact_dir or default_artifact_dir
        self.preprocessor = DataPreprocessor()
        self.feature_engineer: FeatureEngineer | None = None
        self.model = None
        self.model_key: str | None = None
        self.model_display_name: str | None = None
        self._loaded = False

    def load(self, dataset_name: str | None = None, artifact_dir: str | None = None):
        """Loads every artifact required to serve predictions."""
        if dataset_name is not None:
            self.dataset_name = dataset_name.lower()
        if artifact_dir is not None:
            self.artifact_dir = artifact_dir
        elif self.dataset_name == "ciciot2022":
            self.artifact_dir = Config.PROCESSED_2022_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2023":
            self.artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2024":
            self.artifact_dir = Config.PROCESSED_2024_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2025":
            self.artifact_dir = Config.PROCESSED_2025_ARTIFACTS_DIR
        else:
            self.artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR

        if self.dataset_name == "ciciot2022":
            best_dir_name = "best_model_2022"
        elif self.dataset_name == "ciciot2023":
            best_dir_name = "best_model_2023"
        elif self.dataset_name == "ciciot2024":
            best_dir_name = "best_model_2024"
        elif self.dataset_name == "ciciot2025":
            best_dir_name = "best_model_2025"
        else:
            best_dir_name = "best_model_2023"
        best_dir = os.path.join(Config.SAVED_MODELS_DIR, best_dir_name)
        metadata_path = os.path.join(best_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"No trained best model found at {best_dir}. Run `python train_model.py` first."
            )

        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        self.model_key = metadata["model_key"]
        self.model_display_name = metadata["display_name"]

        self.preprocessor.load_artifacts(self.artifact_dir)
        self.feature_engineer = FeatureEngineer.load(artifact_dir=self.artifact_dir)

        num_classes = len(self.preprocessor.target_encoder.classes_)
        registry_entry = Config.MODEL_REGISTRY[self.model_key]
        module = importlib.import_module(registry_entry["module"])
        model_class = getattr(module, registry_entry["class_name"])
        self.model = model_class(num_classes=num_classes)
        self.model.load(best_dir)

        self._loaded = True
        logger.info(
            "PredictionPipeline ready -- serving with best model: %s", self.model_display_name
        )

    def _ensure_loaded(self):
        if not self._loaded:
            self.load()

    @staticmethod
    def _fill_defaults(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize raw input to the canonical unified feature schema."""
        df = df.copy()
        for col in Config.UNIFIED_NUMERIC_COLUMNS:
            if col not in df.columns:
                df[col] = DEFAULT_NUMERIC_VALUE
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(DEFAULT_NUMERIC_VALUE)

        for col in Config.UNIFIED_CATEGORICAL_COLUMNS:
            if col not in df.columns:
                df[col] = DEFAULT_CATEGORICAL.get(col, "other")
            df[col] = df[col].fillna(DEFAULT_CATEGORICAL.get(col, "other")).astype(str)

        for col in Config.UNIFIED_BINARY_COLUMNS:
            if col not in df.columns:
                df[col] = DEFAULT_BINARY_VALUE
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(DEFAULT_BINARY_VALUE).astype(int)

        canonical_order = (
            Config.UNIFIED_NUMERIC_COLUMNS
            + Config.UNIFIED_CATEGORICAL_COLUMNS
            + Config.UNIFIED_BINARY_COLUMNS
        )
        return df[canonical_order]

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._ensure_loaded()

        df = self._fill_defaults(df)
        engineered = self.feature_engineer.add_derived_features(df)
        encoded = self.preprocessor.encode_categorical(engineered, fit=False)

        feature_cols = [
            c for c in encoded.columns
            if c not in (Config.TARGET_COLUMN, "source_dataset", "year")
        ]
        numeric_like_cols = encoded[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        scaled = self.preprocessor.scale_numeric(encoded, feature_cols=numeric_like_cols, fit=False)

        X = scaled[feature_cols]
        X_selected = self.feature_engineer.select_features(X, y=None, fit=False)
        return X_selected

    def predict_single(self, raw_input: dict) -> dict:
        df = pd.DataFrame([raw_input])
        return self.predict_batch(df).iloc[0].to_dict()

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        self._ensure_loaded()

        X_selected = self._transform(df)
        y_pred_encoded = self.model.predict(X_selected)
        y_proba = self.model.predict_proba(X_selected)

        predicted_labels = self.preprocessor.target_encoder.inverse_transform(
            np.asarray(y_pred_encoded).astype(int)
        )
        confidences = y_proba[np.arange(len(y_proba)), np.asarray(y_pred_encoded).astype(int)]

        result = df.copy()
        result["predicted_class"] = predicted_labels
        result["confidence"] = confidences.round(4)
        result["model_used"] = self.model_display_name
        return result

    def predict_proba_breakdown(self, raw_input: dict) -> dict:
        self._ensure_loaded()
        df = pd.DataFrame([raw_input])
        X_selected = self._transform(df)
        y_proba = self.model.predict_proba(X_selected)[0]
        classes = self.preprocessor.target_encoder.classes_
        return {cls: round(float(p), 4) for cls, p in zip(classes, y_proba)}


def main():
    """
    CLI prediction test.

    Runs one sample prediction through the same PredictionPipeline
    used by Flask and also saves the result into the Prediction
    history database.
    """
    import argparse

    from app import app
    from database import db, Prediction

    parser = argparse.ArgumentParser(
        description="Predict using the saved best model."
    )
    parser.add_argument(
        "--dataset",
        choices=["ciciot2022", "ciciot2023", "ciciot2024", "ciciot2025"],
        default="ciciot2023",
        help="Dataset-specific preprocessing and artifact set to use.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Optional custom preprocessing artifact directory.",
    )
    args = parser.parse_args()

    if args.dataset == "ciciot2022":
        processed_dir = Config.PROCESSED_2022_DIR
    elif args.dataset == "ciciot2023":
        processed_dir = Config.PROCESSED_2023_DIR
    elif args.dataset == "ciciot2024":
        processed_dir = Config.PROCESSED_2024_DIR
    else:
        processed_dir = Config.PROCESSED_2025_DIR

    test_path = os.path.join(processed_dir, "test.csv")

    pipeline = PredictionPipeline(
        dataset_name=args.dataset,
        artifact_dir=args.artifact_dir,
    )
    pipeline.load(
        dataset_name=args.dataset,
        artifact_dir=args.artifact_dir,
    )

    if not os.path.exists(test_path):
        print(
            f"No processed test set found at {test_path}; "
            "loaded pipeline only."
        )
        return

    sample_raw = {
        "duration": 0.02,
        "src_bytes": 40,
        "dst_bytes": 0,
        "src_packets": 300,
        "dst_packets": 1,
        "protocol": "tcp",
        "service": "http",
        "state_flag": "S0",
        "error_rate": 0.8,
    }

    result = pipeline.predict_single(sample_raw)

    predicted_class = result["predicted_class"]
    confidence = float(result["confidence"])
    model_used = result["model_used"]

    print("\n[OK] Sample prediction:")
    print(f"  Predicted class : {predicted_class}")
    print(f"  Confidence      : {confidence}")
    print(f"  Model used      : {model_used}")

    try:
        with app.app_context():
            record = Prediction(
                user_id=None,
                input_source="cli",
                source_filename=None,
                predicted_class=predicted_class,
                confidence=confidence,
                model_used=model_used,
            )

            db.session.add(record)
            db.session.commit()

            print("\n[OK] Prediction saved to database.")
            print(f"  Prediction ID : {record.id}")

    except Exception as exc:
        db.session.rollback()
        print("\n[ERROR] Prediction was NOT saved to database.")
        print(f"  Reason: {exc}")
        logger.exception("CLI prediction database save failed")


if __name__ == "__main__":
    main()