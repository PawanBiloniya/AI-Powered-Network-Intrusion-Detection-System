import os

import pandas as pd

from config import Config
from preprocess import DataPreprocessor


def test_ciciot2023_raw_splits_load_and_have_expected_columns():
    preprocessor = DataPreprocessor()
    frames = preprocessor.load_ciciot2023_raw_data()

    assert set(frames) == {"train", "val", "test"}
    for split_name, df in frames.items():
        assert "label" in df.columns
        assert not df.empty
        assert "flow_duration" in df.columns
        assert df.shape[1] >= 20


def test_ciciot2023_pipeline_generates_train_val_test_splits():
    preprocessor = DataPreprocessor()
    raw_frames = preprocessor.load_ciciot2023_raw_data()

    samples = {name: df.head(2000).copy() for name, df in raw_frames.items()}
    mapped = {name: preprocessor.map_ciciot2023(df) for name, df in samples.items()}
    cleaned = {}
    for name, df in mapped.items():
        cleaned_df, report = preprocessor.clean_ciciot2023_data(df)
        cleaned[name] = cleaned_df
        assert len(cleaned_df) > 0
        assert "attack_category" in cleaned_df.columns
        assert cleaned_df["attack_category"].notna().all()

    sample_train = cleaned["train"]
    assert len(sample_train.columns) >= 20
    assert "duration" in sample_train.columns
    assert "protocol" in sample_train.columns
    assert "attack_category" in sample_train.columns


def test_ciciot2023_target_mapping_keeps_project_taxonomy():
    preprocessor = DataPreprocessor()
    raw_frames = preprocessor.load_ciciot2023_raw_data()
    mapped = {name: preprocessor.map_ciciot2023(df.head(2000)) for name, df in raw_frames.items()}

    mapped_values = set().union(*[set(df["attack_category"].dropna().astype(str).unique()) for df in mapped.values()])
    assert mapped_values
    assert mapped_values.issubset(set(Config.ATTACK_CLASSES))
