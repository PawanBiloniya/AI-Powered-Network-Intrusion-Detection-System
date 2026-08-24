import os

import numpy as np
import pandas as pd

from config import Config
from feature_engineering import FeatureEngineer
from models.base_model import BaseModel
from predict import PredictionPipeline
from preprocess import DataPreprocessor
from train_model import TrainingOrchestrator


def test_ciciot2022_raw_files_are_loaded_and_binary_labeled():
    preprocessor = DataPreprocessor()
    raw_df = preprocessor.load_ciciot2022_raw_data()

    assert "Label" in raw_df.columns
    assert set(raw_df["Label"].dropna().astype(int).unique()) <= {0, 1}
    assert set(raw_df["Attack Name"].dropna().astype(str).unique()) <= {"Benign Traffic", "DoS TCP Flood"}


def test_ciciot2022_pipeline_generates_train_val_test_splits():
    preprocessor = DataPreprocessor()
    result = preprocessor.run_ciciot2022_pipeline(
        output_dir=Config.PROCESSED_2022_DIR,
        artifact_dir=Config.PROCESSED_2022_ARTIFACTS_DIR,
    )

    expected_paths = [
        os.path.join(Config.PROCESSED_2022_DIR, "train.csv"),
        os.path.join(Config.PROCESSED_2022_DIR, "val.csv"),
        os.path.join(Config.PROCESSED_2022_DIR, "test.csv"),
        os.path.join(Config.PROCESSED_2022_DIR, "preprocessing_summary.json"),
    ]
    for path in expected_paths:
        assert os.path.exists(path), f"Missing expected output: {path}"

    train_df = pd.read_csv(expected_paths[0])
    val_df = pd.read_csv(expected_paths[1])
    test_df = pd.read_csv(expected_paths[2])

    assert train_df.shape[1] == val_df.shape[1] == test_df.shape[1]
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0
    assert set(train_df.iloc[:, -1].unique()).issubset({0, 1})
    assert set(val_df.iloc[:, -1].unique()).issubset({0, 1})
    assert set(test_df.iloc[:, -1].unique()).issubset({0, 1})
    assert result["selected_features"]
    assert result["summary"]["selected_feature_count"] == len(result["selected_features"])


def test_ciciot2022_training_orchestrator_uses_2022_path_and_binary_target():
    orchestrator = TrainingOrchestrator(model_keys=["random_forest"], dataset_name="ciciot2022")
    X_train, y_train, X_val, y_val, X_test, y_test = orchestrator.load_processed_data()

    assert orchestrator.processed_dir == Config.PROCESSED_2022_DIR
    assert set(np.unique(y_train)).issubset({0, 1})
    assert set(np.unique(y_val)).issubset({0, 1})
    assert set(np.unique(y_test)).issubset({0, 1})
    assert orchestrator.num_classes == 2
    assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1]


def test_ciciot2022_artifacts_are_loaded_from_2022_dir():
    artifact_dir = Config.PROCESSED_2022_ARTIFACTS_DIR
    assert os.path.isdir(artifact_dir)
    for filename in [
        "scaler.pkl",
        "target_encoder.pkl",
        "label_encoders.pkl",
        "feature_selector.pkl",
        "feature_engineering.json",
    ]:
        assert os.path.exists(os.path.join(artifact_dir, filename)), f"Missing {filename} in {artifact_dir}"

    preprocessor = DataPreprocessor()
    preprocessor.load_artifacts(artifact_dir=artifact_dir)
    feature_engineer = FeatureEngineer.load(artifact_dir=artifact_dir)
    assert preprocessor.target_encoder is not None
    assert feature_engineer.selected_features_


def test_xgboost_binary_class_weight_is_calculated():
    y = np.array([0, 0, 1, 1, 1, 1])
    weight = BaseModel.compute_scale_pos_weight(y)
    assert weight == 0.5


def test_prediction_pipeline_supports_2022_preprocessing_artifacts():
    pipeline = PredictionPipeline(dataset_name="ciciot2022")
    pipeline.preprocessor.load_artifacts(artifact_dir=Config.PROCESSED_2022_ARTIFACTS_DIR)
    pipeline.feature_engineer = FeatureEngineer.load(artifact_dir=Config.PROCESSED_2022_ARTIFACTS_DIR)
    pipeline._loaded = True

    sample = {
        "duration": 1.0,
        "src_bytes": 100,
        "dst_bytes": 50,
        "src_packets": 10,
        "dst_packets": 5,
        "src_pkt_rate": 1.0,
        "dst_pkt_rate": 0.5,
        "syn_count": 1,
        "ack_count": 1,
        "error_rate": 0.1,
        "same_service_rate": 0.5,
        "diff_service_rate": 0.2,
        "num_failed_logins": 0,
        "ttl_src": 64,
        "ttl_dst": 64,
        "protocol": "tcp",
        "service": "http",
        "state_flag": "SF",
        "logged_in": 0,
        "is_host_login": 0,
        "is_guest_login": 0,
    }
    transformed = pipeline._transform(pd.DataFrame([sample]))
    assert transformed.shape[1] > 0
    assert transformed.shape[1] == len(pipeline.feature_engineer.selected_features_)


def test_binary_roc_auc_metric_uses_positive_class_probability():
    y_true = np.array([0, 1, 1, 0], dtype=int)
    y_pred = np.array([0, 1, 1, 0], dtype=int)
    y_proba = np.array(
        [
            [0.85, 0.15],
            [0.20, 0.80],
            [0.10, 0.90],
            [0.75, 0.25],
        ],
        dtype=float,
    )
    metrics = BaseModel.compute_metrics(y_true, y_pred, y_proba, 2)
    assert metrics["roc_auc"] is not None
    assert 0.0 <= metrics["roc_auc"] <= 1.0
