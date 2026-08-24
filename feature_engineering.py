"""
feature_engineering.py
==========================================================
Feature Engineering + Feature Selection module.

Responsibilities:
  1. Derive new, higher-signal features from the unified base
     columns produced by preprocess.py's dataset-merging step
     (e.g. traffic ratios, rates, and a composite login-risk
     score) -- this is what "Feature Engineering" means in the
     project spec.
  2. Reduce the resulting feature matrix down to the most
     informative top-K columns using a configurable statistical
     or model-based selection method -- "Feature Selection".

This module operates purely on pandas DataFrames / numpy arrays
and has no knowledge of Flask, SQLAlchemy, or specific model
architectures, so it can be reused identically by the training
pipeline (Phase 3) and by the live prediction pipeline (predict.py).
==========================================================
"""

import json
import os

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    f_classif,
)
from sklearn.ensemble import RandomForestClassifier

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

EPS = 1e-6

# Numeric columns that tend to be heavily right-skewed (byte/rate
# counts) and benefit from a log1p transform before scaling.
SKEWED_COLUMNS = [
    "src_bytes", "dst_bytes", "src_packets", "dst_packets",
    "total_bytes", "total_packets", "bytes_per_second",
    "packets_per_second",
]


def _mutual_info_score_func(X, y):
    """
    Module-level (picklable) wrapper around mutual_info_classif with
    a fixed random_state. Using a lambda here instead would make the
    fitted SelectKBest object unpicklable by joblib/pickle, breaking
    artifact persistence -- so this must stay a real function.
    """
    return mutual_info_classif(X, y, random_state=Config.RANDOM_STATE)


class FeatureEngineer:
    """
    Encapsulates derived-feature construction and feature selection
    for the AI_IDS pipeline. A fitted instance (i.e. after calling
    `select_features` with `fit=True`) can be persisted with
    `save()` and later restored with `load()` so that identical
    transforms are applied at inference time.
    """

    def __init__(self):
        self.selected_features_: list[str] = []
        self.selector_ = None
        self.selection_method: str = Config.FEATURE_SELECTION_METHOD
        self.k: int = Config.NUM_FEATURES_TO_SELECT

    # --------------------------------------------------------
    # Step 1: Derived feature construction
    # --------------------------------------------------------
    def add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds new engineered columns to `df` based on the unified
        base schema (Config.UNIFIED_NUMERIC_COLUMNS). Must be
        called AFTER cleaning (no NaNs/inf in the base numeric
        columns) and BEFORE categorical encoding / scaling.
        """
        df = df.copy()
        logger.info("Engineering derived features on %d rows", len(df))

        # Some flow-based datasets do not contain login/service/TTL fields.
        # Provide safe defaults so the unified feature-engineering pipeline
        # works across all supported datasets.
        optional_defaults = {
            "num_failed_logins": 0,
            "logged_in": 0,
            "is_guest_login": 0,
            "is_host_login": 0,
            "ttl_src": 0,
            "ttl_dst": 0,
            "same_service_rate": 0,
            "diff_service_rate": 0,
        }

        for col, default in optional_defaults.items():
            if col not in df.columns:
                df[col] = default
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default)

        df["total_bytes"] = df["src_bytes"] + df["dst_bytes"]
        df["total_packets"] = df["src_packets"] + df["dst_packets"]

        df["byte_ratio"] = df["src_bytes"] / (df["dst_bytes"] + EPS)
        df["packet_ratio"] = df["src_packets"] / (df["dst_packets"] + EPS)

        df["avg_packet_size_src"] = df["src_bytes"] / (df["src_packets"] + EPS)
        df["avg_packet_size_dst"] = df["dst_bytes"] / (df["dst_packets"] + EPS)

        df["bytes_per_second"] = df["total_bytes"] / (df["duration"] + EPS)
        df["packets_per_second"] = df["total_packets"] / (df["duration"] + EPS)

        df["syn_ack_ratio"] = df["syn_count"] / (df["ack_count"] + EPS)

        # Composite login-risk score.
        # Some flow-based datasets (including CICIoT2025) do not
        # contain login-related fields. Use safe defaults so the
        # unified feature pipeline remains compatible across datasets.
        for col in ["num_failed_logins", "logged_in", "is_guest_login", "is_host_login"]:
            if col not in df.columns:
                df[col] = 0
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        df["login_risk_score"] = (
            df["num_failed_logins"] * (1 - df["logged_in"])
            + df["is_guest_login"] * 2
            + df["is_host_login"] * 2
        )

        # TTL asymmetry can hint at spoofed / reflected traffic.
        df["ttl_diff"] = (df["ttl_src"] - df["ttl_dst"]).abs()

        # Service diversity signal used heavily by scan-type attacks.
        df["service_diversity"] = df["diff_service_rate"] - df["same_service_rate"]

        # Log-transform heavy-tailed columns to reduce the influence
        # of extreme values (also mitigates the synthetic outliers
        # injected by data_generator.py / any long-tailed real data).
        for col in SKEWED_COLUMNS:
            if col in df.columns:
                df[col] = np.log1p(df[col].clip(lower=0))

        logger.info(
            "Derived feature engineering complete: %d columns total", df.shape[1]
        )
        return df

    # --------------------------------------------------------
    # Step 2: Feature selection
    # --------------------------------------------------------
    def select_features(
        self, X: pd.DataFrame, y: pd.Series, fit: bool = True
    ) -> pd.DataFrame:
        """
        Selects the top-K most informative features from X using
        the configured method:
          - "mutual_info": mutual_info_classif (captures non-linear
            relationships, works well with mixed feature types)
          - "anova_f": f_classif (fast linear-relationship test)
          - "rf_importance": Random Forest feature_importances_

        When `fit=False`, the previously fitted feature list is
        reused (for applying the exact same selection at inference
        time), and X is simply subset to those columns.
        """
        if not fit:
            if not self.selected_features_:
                raise RuntimeError(
                    "FeatureEngineer.select_features called with fit=False "
                    "before any features were selected/loaded."
                )
            missing = [c for c in self.selected_features_ if c not in X.columns]
            if missing:
                raise ValueError(f"Columns missing at inference time: {missing}")
            return X[self.selected_features_]

        k = min(self.k, X.shape[1])
        logger.info(
            "Selecting top-%d features using method='%s' from %d candidates",
            k, self.selection_method, X.shape[1],
        )

        if self.selection_method == "mutual_info":
            selector = SelectKBest(score_func=_mutual_info_score_func, k=k)
            selector.fit(X, y)
            support = selector.get_support()
            scores = selector.scores_

        elif self.selection_method == "anova_f":
            selector = SelectKBest(score_func=f_classif, k=k)
            selector.fit(X, y)
            support = selector.get_support()
            scores = selector.scores_

        elif self.selection_method == "rf_importance":
            rf = RandomForestClassifier(
                n_estimators=200, random_state=Config.RANDOM_STATE, n_jobs=-1
            )
            rf.fit(X, y)
            importances = rf.feature_importances_
            top_idx = np.argsort(importances)[::-1][:k]
            support = np.zeros(X.shape[1], dtype=bool)
            support[top_idx] = True
            scores = importances
            selector = rf

        else:
            raise ValueError(f"Unknown feature selection method: {self.selection_method}")

        self.selected_features_ = list(X.columns[support])
        self.selector_ = selector

        ranked = sorted(
            zip(X.columns, scores), key=lambda pair: pair[1], reverse=True
        )
        logger.info(
            "Feature selection complete. Top 5 features: %s",
            [f"{name} ({score:.4f})" for name, score in ranked[:5]],
        )

        return X[self.selected_features_]

    # --------------------------------------------------------
    # Persistence
    # --------------------------------------------------------
    def save(self, filename: str = "feature_engineering.json", artifact_dir: str | None = None) -> str:
        """Persists the selected feature list + method to disk."""
        target_dir = artifact_dir or Config.PREPROCESSING_ARTIFACTS_DIR
        os.makedirs(target_dir, exist_ok=True)
        path = os.path.join(target_dir, filename)
        payload = {
            "selection_method": self.selection_method,
            "k": self.k,
            "selected_features": self.selected_features_,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

        # Persist the fitted selector object too (needed for
        # rf_importance's model, harmless for SelectKBest objects).
        if self.selector_ is not None:
            joblib.dump(
                self.selector_,
                os.path.join(target_dir, "feature_selector.pkl"),
            )

        logger.info("Saved feature engineering artifacts to %s", path)
        return path

    @classmethod
    def load(cls, filename: str = "feature_engineering.json", artifact_dir: str | None = None) -> "FeatureEngineer":
        """Restores a previously fitted FeatureEngineer from disk.

        Tries the provided artifact_dir first (dataset-specific), then
        falls back to Config.PREPROCESSING_ARTIFACTS_DIR for backward
        compatibility with previously-saved artifacts.
        """
        candidate_dirs = []
        if artifact_dir:
            candidate_dirs.append(artifact_dir)
        candidate_dirs.append(Config.PREPROCESSING_ARTIFACTS_DIR)

        last_exc = None
        for target_dir in candidate_dirs:
            path = os.path.join(target_dir, filename)
            try:
                if not os.path.exists(path):
                    raise FileNotFoundError(path)
                with open(path, "r") as f:
                    payload = json.load(f)

                fe = cls()
                fe.selection_method = payload["selection_method"]
                fe.k = payload["k"]
                fe.selected_features_ = payload["selected_features"]

                selector_path = os.path.join(target_dir, "feature_selector.pkl")
                if os.path.exists(selector_path):
                    fe.selector_ = joblib.load(selector_path)

                logger.info("Loaded feature engineering artifacts from %s", path)
                return fe
            except Exception as exc:
                last_exc = exc
                logger.debug("Feature engineering artifacts not found in %s: %s", target_dir, exc)

        raise FileNotFoundError(f"No saved feature engineering artifacts found in any candidate dirs: {candidate_dirs}") from last_exc

    # --------------------------------------------------------
    # Convenience end-to-end entry point
    # --------------------------------------------------------
    def run(self, df: pd.DataFrame, target_column: str = None, fit: bool = True):
        """
        Full feature-engineering + selection pass.

        Returns (X_selected, y, engineered_df) where `engineered_df`
        is the intermediate DataFrame (all derived columns, before
        selection) -- useful for debugging / reporting.
        """
        target_column = target_column or Config.TARGET_COLUMN
        engineered_df = self.add_derived_features(df)

        y = engineered_df[target_column] if target_column in engineered_df.columns else None
        feature_cols = [c for c in engineered_df.columns if c != target_column]
        X = engineered_df[feature_cols]

        # Feature selection requires purely numeric input; categorical
        # columns must already be encoded by preprocess.py before
        # this point when running the full pipeline.
        non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric and fit:
            logger.warning(
                "Non-numeric columns present at feature-selection time "
                "(should be encoded first): %s", non_numeric,
            )

        if y is not None:
            X_selected = self.select_features(X, y, fit=fit)
        else:
            # Inference-time call with no target column available.
            X_selected = self.select_features(X, y=None, fit=False)

        return X_selected, y, engineered_df
