import os

import pandas as pd

from config import Config
from preprocess import DataPreprocessor


def test_ciciot2025_benign_mapping_uses_normal_category():
    preprocessor = DataPreprocessor()
    path = os.path.join(Config.RAW_DATASET_DIR, "2025", "benign_data", "benign_samples_1sec.csv")
    df = pd.read_csv(path, nrows=200)
    mapped = preprocessor.map_ciciot2025(df)

    assert "attack_category" in mapped.columns
    assert set(mapped["attack_category"].unique()).issubset({"Normal"})


def test_ciciot2025_attack_mapping_uses_project_taxonomy():
    preprocessor = DataPreprocessor()
    path = os.path.join(Config.RAW_DATASET_DIR, "2025", "attack_data", "attack_samples_1sec.csv")
    df = pd.read_csv(path, nrows=200)
    mapped = preprocessor.map_ciciot2025(df)

    assert "attack_category" in mapped.columns
    assert set(mapped["attack_category"].unique()).issubset({
        "Normal",
        "DoS",
        "DDoS",
        "Port Scan",
        "Unauthorized Access",
        "Botnet",
        "Brute Force",
        "Web Attack",
    })


def test_ciciot2025_mapping_removes_raw_metadata_and_label_columns():
    preprocessor = DataPreprocessor()
    attack_path = os.path.join(Config.RAW_DATASET_DIR, "2025", "attack_data", "attack_samples_1sec.csv")
    df = pd.read_csv(attack_path, nrows=50)
    mapped = preprocessor.map_ciciot2025(df)

    for col in [
        "device_name",
        "device_mac",
        "label_full",
        "label1",
        "label2",
        "label3",
        "label4",
        "timestamp",
        "timestamp_start",
        "timestamp_end",
    ]:
        assert col not in mapped.columns
    assert "attack_category" in mapped.columns
    assert mapped["attack_category"].notna().all()
