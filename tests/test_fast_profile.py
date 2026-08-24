import os
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from config import Config
from train_model import TrainingOrchestrator


def test_fast_profile_model_selection():
    orchestrator = TrainingOrchestrator(profile='fast')
    # fast profile should select only RF and XGBoost
    assert set(orchestrator.model_keys) == set(['random_forest', 'xgboost'])


def test_sampling_preserves_classes():
    # load a small sample from processed 2023 train
    train_csv = os.path.join(Config.PROCESSED_2023_DIR, 'train.csv')
    df = pd.read_csv(train_csv)
    sample_size = min(200, len(df))
    df_small = df.sample(n=sample_size, random_state=Config.RANDOM_STATE)
    X = df_small.drop(columns=[Config.TARGET_COLUMN]).values
    y = df_small[Config.TARGET_COLUMN].values

    orchestrator = TrainingOrchestrator()
    Xs, ys, actual = orchestrator.sample_train_dataset(X, y, sample_size=100, seed=42)
    # check sizes
    assert len(ys) == 100
    # check that all classes present in sample are subset of original classes
    assert set(np.unique(ys)).issubset(set(np.unique(y)))


def test_fast_profile_does_not_modify_test_split():
    # Ensure sample flag does not touch test.csv
    orchestrator = TrainingOrchestrator(profile='fast', train_sample_size=50, train_sample_seed=1)
    processed_dir = Config.PROCESSED_2023_DIR
    # load test set
    test_csv = os.path.join(processed_dir, 'test.csv')
    df_test_before = pd.read_csv(test_csv)
    # call run up to memmap creation but avoid heavy training by setting model_keys empty
    orchestrator.model_keys = []
    orchestrator.processed_dir = processed_dir
    orchestrator.artifact_dir = os.path.join(processed_dir, 'artifacts', 'test_fast_profile')
    # call run which will create memmaps and sampling
    orchestrator.run()
    df_test_after = pd.read_csv(test_csv)
    # test set file must be unchanged
    assert df_test_before.shape == df_test_after.shape
    assert list(df_test_before.columns) == list(df_test_after.columns)


def test_sampling_metadata_in_reports(tmp_path):
    orchestrator = TrainingOrchestrator(profile='fast', train_sample_size=50, train_sample_seed=7)
    orchestrator.original_training_size = 200
    orchestrator.training_sample_info = {"requested": 50, "actual": 50}
    orchestrator.results = {
        "random_forest": {
            "model_key": "random_forest",
            "display_name": "Random Forest",
            "status": "completed",
            "metrics": {
                "accuracy": 0.9,
                "precision": 0.9,
                "recall": 0.9,
                "f1_score": 0.9,
                "roc_auc": 0.9,
                "training_time_sec": 1.0,
                "prediction_time_ms": 0.1,
                "confusion_matrix": [[1, 0], [0, 1]],
            },
        }
    }

    old_reports_dir = Config.REPORTS_DIR
    Config.REPORTS_DIR = str(tmp_path)
    try:
        orchestrator._write_comparison_report(best_metadata=None)
        csv_path = os.path.join(Config.REPORTS_DIR, "model_comparison.csv")
        json_path = os.path.join(Config.REPORTS_DIR, "model_comparison.json")
        df = pd.read_csv(csv_path)
        for col in ["sampling_enabled", "training_sample_size", "original_training_size", "training_sample_seed"]:
            assert col in df.columns
        with open(json_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        assert "sampling" in report
        for key in ["sampling_enabled", "training_sample_size", "original_training_size", "training_sample_seed"]:
            assert key in report["sampling"]
    finally:
        Config.REPORTS_DIR = old_reports_dir


def test_ciciot2024_dataset_selection_maps_to_processed_dir():
    orchestrator = TrainingOrchestrator(dataset_name="ciciot2024")
    assert orchestrator.dataset_name == "ciciot2024"
    assert orchestrator.processed_dir == Config.PROCESSED_2024_DIR
    assert orchestrator.artifact_dir == Config.PROCESSED_2024_ARTIFACTS_DIR


def test_train_model_help_lists_ciciot2024_dataset_choice():
    proc = subprocess.run(
        [sys.executable, "train_model.py", "--help"],
        cwd=os.path.dirname(os.path.dirname(__file__)),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ciciot2024" in proc.stdout
