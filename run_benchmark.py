"""
Small benchmark script to compare DataFrame->NumPy conversion vs memmap caching
for a representative sample of the CICIoT2023 processed train split.

Measures:
 - CSV load time
 - DF -> NumPy conversion time
 - Memmap creation time
 - Memmap load time
 - RandomForest training time
 - XGBoost training time
 - Approximate peak memory via psutil or resource

Constraints respected:
 - Does NOT modify project source code
 - Uses a small representative sample
 - Does NOT run deep models

Run with project's Python 3.12 venv: .venv312/bin/python run_benchmark.py
"""

import os
import time
import traceback
import tempfile
import json

import numpy as np
import pandas as pd
from config import Config

try:
import psutil
except Exception:
psutil = None

SAMPLE_SIZE = 5000  # conservative sample for quick runs
RANDOM_STATE = Config.RANDOM_STATE

PROCESSED_2023_DIR = Config.PROCESSED_2023_DIR
ARTIFACT_DIR = os.path.join(Config.PROCESSED_2023_ARTIFACTS_DIR, "benchmark")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

TRAIN_CSV = os.path.join(PROCESSED_2023_DIR, "train.csv")
if not os.path.exists(TRAIN_CSV):
raise FileNotFoundError(f"Train CSV not found: {TRAIN_CSV}")

def mem_mb():
    if psutil:
        return psutil.Process().memory_info().rss / (1024*1024)
    else:
        import resource
    # ru_maxrss is in bytes on macOS? On Linux it's kilobytes. We provide a best-effort.
    try:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss / 1024.0
    except Exception:
        return 0.0


def time_fn(fn, *args, **kwargs):
    t0 = time.perf_counter()
    res = fn(*args, **kwargs)
    t1 = time.perf_counter()
    return res, t1 - t0

# Baseline: CSV load + DataFrame->NumPy + RF/XGB training
print("Starting baseline benchmark (DataFrame->NumPy conversion path)...")
baseline = {}
try:
    t0_total = time.perf_counter()
    t0_mem = mem_mb()

    df, t_load = time_fn(pd.read_csv, TRAIN_CSV)
    baseline['csv_load_sec'] = t_load
    print(f"CSV load: {t_load:.3f}s")

    df_sample = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE)

    (X_df, y_df), t_conv = time_fn(lambda d: (d.drop(columns=[Config.TARGET_COLUMN]), d[Config.TARGET_COLUMN]), df_sample)
    baseline['df_select_sec'] = t_conv
    # conversion to numpy
    X_np, t_to_np = time_fn(lambda x: x.values.astype('float32'), X_df)
    y_np, t_to_ynp = time_fn(lambda y: y.values.reshape(-1,), y_df)
    baseline['df_to_numpy_sec'] = t_to_np + t_to_ynp
    print(f"DF->NumPy conversion: {baseline['df_to_numpy_sec']:.3f}s")

    # measure memory after conversion
    baseline['mem_after_conversion_mb'] = mem_mb()

    # Train RandomForest (small n_estimators for benchmark)
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=RANDOM_STATE)
    _, t_rf = time_fn(rf.fit, X_np, y_np)
    baseline['rf_train_sec'] = t_rf
    print(f"RF train: {t_rf:.3f}s")

    # Train XGBoost if available
    try:
        import xgboost as xgb
        xgb_clf = xgb.XGBClassifier(n_estimators=50, tree_method='hist', n_jobs=-1, random_state=RANDOM_STATE)
        _, t_xgb = time_fn(xgb_clf.fit, X_np, y_np)
        baseline['xgb_train_sec'] = t_xgb
        print(f"XGBoost train: {t_xgb:.3f}s")
    except Exception as exc:
        baseline['xgb_train_sec'] = None
        baseline['xgb_error'] = str(exc)
        print(f"XGBoost not available or failed: {exc}")

    t_total = time.perf_counter() - t0_total
    baseline['total_sec'] = t_total
    baseline['mem_end_mb'] = mem_mb()
    print(f"Baseline total: {t_total:.3f}s")

except Exception as exc:
    print("Baseline benchmark failed:", exc)
    print(traceback.format_exc())

# Optimized: create memmap and load it
print("\nStarting optimized benchmark (memmap caching path)...")
opt = {}
try:
    t0_total = time.perf_counter()
    t0_mem = mem_mb()

    # Re-use the same df_sample to keep dataset identical; create memmaps
    X_path = os.path.join(ARTIFACT_DIR, "X_sample.npy")
    y_path = os.path.join(ARTIFACT_DIR, "y_sample.npy")

    # create memmap (overwrite if exists to ensure fairness)
    if os.path.exists(X_path):
        try:
            os.remove(X_path)
        except Exception:
            pass
    if os.path.exists(y_path):
        try:
            os.remove(y_path)
        except Exception:
            pass

    # create arrays from df_sample (we still need df since we didn't keep X_np)
    df2 = pd.read_csv(TRAIN_CSV)
    df2_sample = df2.sample(n=min(SAMPLE_SIZE, len(df2)), random_state=RANDOM_STATE)
    X_df2 = df2_sample.drop(columns=[Config.TARGET_COLUMN])
    y_df2 = df2_sample[Config.TARGET_COLUMN]

    # time memmap creation
    def create_memmap(path, arr):
        arr_np = np.asarray(arr, dtype='float32') if arr.ndim == 2 else np.asarray(arr)
        mm = np.lib.format.open_memmap(path, mode='w+', dtype=arr_np.dtype, shape=arr_np.shape)
        mm[:] = arr_np
        # flush
        del arr_np
        return mm

    _, t_mm_create_X = time_fn(create_memmap, X_path, X_df2.values.astype('float32'))
    _, t_mm_create_y = time_fn(create_memmap, y_path, y_df2.values.reshape(-1,))
    opt['memmap_create_sec'] = t_mm_create_X + t_mm_create_y
    print(f"Memmap creation: {opt['memmap_create_sec']:.3f}s")

    # time memmap load
    _, t_mm_load_X = time_fn(np.load, X_path, mmap_mode='r')
    _, t_mm_load_y = time_fn(np.load, y_path, mmap_mode='r')
    opt['memmap_load_sec'] = t_mm_load_X + t_mm_load_y
    print(f"Memmap load: {opt['memmap_load_sec']:.3f}s")

    X_mmap = np.load(X_path, mmap_mode='r')
    y_mmap = np.load(y_path, mmap_mode='r')

    opt['mem_after_load_mb'] = mem_mb()

    # Train RF on memmap
    from sklearn.ensemble import RandomForestClassifier
    rf2 = RandomForestClassifier(n_estimators=50, n_jobs=-1, random_state=RANDOM_STATE)
    _, t_rf2 = time_fn(rf2.fit, X_mmap, y_mmap)
    opt['rf_train_sec'] = t_rf2
    print(f"RF train (memmap): {t_rf2:.3f}s")

    # Train XGBoost on memmap
    try:
        import xgboost as xgb
        xgb2 = xgb.XGBClassifier(n_estimators=50, tree_method='hist', n_jobs=-1, random_state=RANDOM_STATE)
        _, t_xgb2 = time_fn(xgb2.fit, X_mmap, y_mmap)
        opt['xgb_train_sec'] = t_xgb2
        print(f"XGBoost train (memmap): {t_xgb2:.3f}s")
    except Exception as exc:
        opt['xgb_train_sec'] = None
        opt['xgb_error'] = str(exc)
        print(f"XGBoost not available or failed: {exc}")

    t_total = time.perf_counter() - t0_total
    opt['total_sec'] = t_total
    opt['mem_end_mb'] = mem_mb()
    print(f"Optimized total: {t_total:.3f}s")

except Exception as exc:
    print("Optimized benchmark failed:", exc)
    print(traceback.format_exc())

# Summarize
summary = {"baseline": baseline, "optimized": opt}
print("\nBENCHMARK SUMMARY:")
print(json.dumps(summary, indent=2))

# Save results to artifact_dir
try:
    with open(os.path.join(ARTIFACT_DIR, "benchmark_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved benchmark_summary.json to", ARTIFACT_DIR)
except Exception as exc:
    print("Could not save summary:", exc)
