import os
import shutil

import pandas as pd

from config import Config
from preprocess import DataPreprocessor


def test_ciciot2024_loader_handles_multiple_csvs(tmp_path):
    source_dir = os.path.join(Config.RAW_DATASET_DIR, "2024")
    csv_files = sorted(
        os.path.join(source_dir, name)
        for name in os.listdir(source_dir)
        if name.lower().endswith(".csv")
    )[:2]
    assert len(csv_files) >= 2

    target_dir = tmp_path / "ciciot2024_subset"
    target_dir.mkdir()
    for src in csv_files:
        shutil.copy(src, target_dir / os.path.basename(src))

    preprocessor = DataPreprocessor()
    df = preprocessor.load_ciciot2024_raw_data(raw_dir=str(target_dir))

    assert not df.empty
    assert {"Attack Name", "Label"}.issubset(df.columns)
    assert "Flow Duration" in df.columns
    assert len(df) > 0


def test_ciciot2024_pipeline_keeps_taxonomy_and_cleaning():
    source_dir = os.path.join(Config.RAW_DATASET_DIR, "2024")
    sample_file = sorted(
        os.path.join(source_dir, name)
        for name in os.listdir(source_dir)
        if name.lower().endswith(".csv")
    )[0]

    df = pd.read_csv(sample_file, nrows=2000)
    preprocessor = DataPreprocessor()
    mapped = preprocessor.map_ciciot2024(df)
    assert "attack_category" in mapped.columns
    assert set(mapped["attack_category"].dropna().astype(str).unique())

    cleaned, report = preprocessor.clean_ciciot2024_data(mapped)
    assert "attack_category" in cleaned.columns
    assert cleaned["attack_category"].notna().all()
    assert set(cleaned["attack_category"].unique()).issubset(set(Config.ATTACK_CLASSES))
    assert "duplicates_removed" in report
