"""
train_model.py
==========================================================
Model Training Module + Model Comparison Module.

Orchestrates:
  1. Loading the processed train/val/test splits produced by
     preprocess.py (Phase 2).
  2. Training every model registered in Config.MODEL_REGISTRY
     (Random Forest, XGBoost, CNN+RF, LSTM+RF, CNN+XGBoost,
     Transformer+XGBoost) through the shared BaseModel interface.
  3. Evaluating each on the held-out test set with the full metric
     suite (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion
     Matrix, training time, prediction time).
  4. Persisting every trained model to saved_models/<model_key>/.
  5. Recording each run to the database (TrainingLog + ModelMetric)
     when a database session is available.
  6. Comparing all results and automatically promoting the best
     model (by Config.BEST_MODEL_SELECTION_METRIC) to
     saved_models/best_model/, with metadata.json describing which
     architecture won and why.
  7. Writing a human-readable comparison report to
     reports/model_comparison.json and reports/model_comparison.csv.

Models with unmet optional dependencies (TensorFlow / XGBoost) are
skipped with a clear warning rather than crashing the whole run --
useful in constrained environments and while iterating locally.

Run directly:
    python train_model.py                  # train + compare all 6
    python train_model.py --models random_forest xgboost
    python train_model.py --skip-deep       # RF + XGBoost only
"""

import argparse
import importlib
import json
import os
import shutil
from datetime import datetime, timezone

import pandas as pd
import numpy as np

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

DEEP_MODEL_KEYS = {"cnn_rf", "lstm_rf", "cnn_xgboost", "transformer_xgboost", "cnn_gru"}


class TrainingOrchestrator:
    """
    Trains, evaluates, compares, and persists every candidate model
    architecture registered in Config.MODEL_REGISTRY.
    """

    def __init__(
        self,
        model_keys: list = None,
        dataset_name: str = "ciciot2023",
        processed_dir: str | None = None,
        artifact_dir: str | None = None,
        include_deep: bool = False,
        resume: bool = False,
        profile: str | None = None,
        train_sample_size: int | None = None,
        train_sample_seed: int | None = None,
    ):
        self.dataset_name = (dataset_name or "ciciot2023").lower()
        if self.dataset_name == "ciciot2022":
            default_processed_dir = Config.PROCESSED_2022_DIR
            default_artifact_dir = Config.PROCESSED_2022_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2023":
            default_processed_dir = Config.PROCESSED_2023_DIR
            default_artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2024":
            default_processed_dir = Config.PROCESSED_2024_DIR
            default_artifact_dir = Config.PROCESSED_2024_ARTIFACTS_DIR
        elif self.dataset_name == "ciciot2025":
            default_processed_dir = Config.PROCESSED_2025_DIR
            default_artifact_dir = Config.PROCESSED_2025_ARTIFACTS_DIR
        else:
            default_processed_dir = Config.PROCESSED_2023_DIR
            default_artifact_dir = Config.PROCESSED_2023_ARTIFACTS_DIR
        self.processed_dir = processed_dir or default_processed_dir
        self.artifact_dir = artifact_dir or default_artifact_dir

        # assign profile and sampling settings early so model selection can use them
        self.profile = profile
        self.train_sample_size = train_sample_size
        self.train_sample_seed = train_sample_seed

        # By default do not include heavy deep-hybrid models unless explicitly requested
        if model_keys is None:
            # Profile-based defaults
            if self.profile == "fast":
                # fast: only classical fast models
                self.model_keys = [k for k in Config.MODEL_REGISTRY.keys() if k in ("random_forest", "xgboost")]
            else:
                if include_deep:
                    self.model_keys = list(Config.MODEL_REGISTRY.keys())
                else:
                    self.model_keys = [k for k in Config.MODEL_REGISTRY.keys() if k not in DEEP_MODEL_KEYS]
        else:
            self.model_keys = model_keys

        self.include_deep = include_deep
        self.resume = resume
        self.results: dict = {}
        self.num_classes: int | None = None
        self.training_sample_info = None
        self.original_training_size: int | None = None

    # --------------------------------------------------------
    # Data loading
    # --------------------------------------------------------
    def load_processed_data(self):
        processed_dir = self.processed_dir
        required = ["train.csv", "val.csv", "test.csv"]
        missing = [f for f in required if not os.path.exists(os.path.join(processed_dir, f))]
        if missing:
            raise FileNotFoundError(
                f"Missing processed dataset file(s) {missing} in {processed_dir}. "
                "Run `python preprocess.py` first."
            )

        train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
        val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
        test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

        target = Config.TARGET_COLUMN
        X_train, y_train = train_df.drop(columns=[target]), train_df[target]
        X_val, y_val = val_df.drop(columns=[target]), val_df[target]
        X_test, y_test = test_df.drop(columns=[target]), test_df[target]

        self.num_classes = int(
            pd.concat([y_train, y_val, y_test]).nunique()
        )

        if self.dataset_name == "ciciot2022":
            logger.info(
                "Loaded CICIoT2022 processed data: train=%d val=%d test=%d, num_classes=%d, features=%d",
                len(X_train), len(X_val), len(X_test), self.num_classes, X_train.shape[1],
            )
        else:
            logger.info(
                "Loaded processed data: train=%d val=%d test=%d, num_classes=%d, features=%d",
                len(X_train), len(X_val), len(X_test), self.num_classes, X_train.shape[1],
            )
        return X_train, y_train, X_val, y_val, X_test, y_test

    # --------------------------------------------------------
    # Dynamic model instantiation
    # --------------------------------------------------------
    @staticmethod
    def _instantiate_model(model_key: str, num_classes: int):
        registry_entry = Config.MODEL_REGISTRY[model_key]
        module = importlib.import_module(registry_entry["module"])
        model_class = getattr(module, registry_entry["class_name"])
        return model_class(num_classes=num_classes)

    # --------------------------------------------------------
    # Train + evaluate a single model
    # --------------------------------------------------------
    def _train_one(self, model_key, X_train, y_train, X_val, y_val, X_test, y_test):
        import time

        display_name = Config.MODEL_REGISTRY[model_key]["display_name"]
        logger.info("=" * 60)
        logger.info("Training model: %s (%s)", display_name, model_key)
        logger.info("=" * 60)

        try:
            model = self._instantiate_model(model_key, self.num_classes)
        except ImportError as exc:
            logger.warning("Skipping %s -- missing optional dependency: %s", display_name, exc)
            return {
                "model_key": model_key, "display_name": display_name,
                "status": "skipped", "error_message": str(exc),
            }

        try:
            model_dir = os.path.join(Config.SAVED_MODELS_DIR, model_key)
            # Resume / reuse existing trained model if requested and available
            if self.resume and os.path.exists(model_dir):
                try:
                    model.load(model_dir)
                    logger.info("Found existing saved model for %s at %s -- skipping retrain (resume enabled)", display_name, model_dir)
                    start = time.perf_counter()
                    metrics = model.evaluate(X_test, y_test)
                    prediction_time_ms = ((time.perf_counter() - start) / max(len(X_test), 1)) * 1000.0
                    metrics["training_time_sec"] = 0.0
                    metrics["prediction_time_ms"] = prediction_time_ms
                    return {
                        "model_key": model_key, "display_name": display_name,
                        "status": "restored", "metrics": metrics, "model_dir": model_dir,
                    }
                except Exception as exc:
                    logger.warning("Failed to load existing model for %s: %s -- will retrain", display_name, exc)

            start = time.perf_counter()
            model.fit(X_train, y_train, X_val, y_val)
            training_time_sec = time.perf_counter() - start

            start = time.perf_counter()
            metrics = model.evaluate(X_test, y_test)
            prediction_time_ms = ((time.perf_counter() - start) / max(len(X_test), 1)) * 1000.0

            metrics["training_time_sec"] = training_time_sec
            metrics["prediction_time_ms"] = prediction_time_ms

            model.save(model_dir)

            logger.info(
                "%s -> accuracy=%.4f f1=%.4f roc_auc=%s train_time=%.2fs pred_time=%.3fms",
                display_name, metrics["accuracy"], metrics["f1_score"],
                metrics["roc_auc"], training_time_sec, prediction_time_ms,
            )

            return {
                "model_key": model_key, "display_name": display_name,
                "status": "completed", "metrics": metrics, "model_dir": model_dir,
            }

        except Exception as exc:
            logger.exception("Training failed for %s", display_name)
            return {
                "model_key": model_key, "display_name": display_name,
                "status": "failed", "error_message": str(exc),
            }

    # --------------------------------------------------------
    # Full run across every requested model
    # --------------------------------------------------------
    def _get_or_create_memmap(self, name: str, arr, dtype=None):
        """Create or load a numpy memmap for the given array under the artifact_dir.
        Returns a numpy array-like memmap (read-only if already present)."""
        os.makedirs(self.artifact_dir, exist_ok=True)
        path = os.path.join(self.artifact_dir, f"{name}.npy")
        # If memmap exists, load in read-only mode to avoid accidental writes
        if os.path.exists(path):
            try:
                return np.load(path, mmap_mode="r")
            except Exception:
                # Fall through and recreate if reading failed
                pass

        # Create memmap safely using open_memmap to avoid keeping a second full copy in RAM
        arr_np = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
        mm = np.lib.format.open_memmap(path, mode="w+", dtype=arr_np.dtype, shape=arr_np.shape)
        mm[:] = arr_np
        # Flush to disk and return the memmap (read-write view)
        del arr_np
        return mm

    def sample_train_dataset(self, X_train, y_train, sample_size: int, seed: int | None = None):
        """Return stratified sample (X_sample, y_sample) of requested sample_size.
        Does not modify inputs. Uses sklearn.model_selection.train_test_split under the hood.
        """
        try:
            from sklearn.model_selection import train_test_split
        except Exception as exc:
            raise ImportError("scikit-learn is required for stratified sampling") from exc

        total = len(y_train)
        if sample_size is None or sample_size >= total:
            return X_train, y_train, total

        # train_test_split with train_size=int works for stratified sampling
        Xs, _, ys, _ = train_test_split(
            X_train, y_train, train_size=sample_size, stratify=y_train, random_state=seed
        )
        return Xs, ys, len(ys)

    def _sampling_metadata(self) -> dict:
        sample_seed = (
            int(self.train_sample_seed)
            if self.train_sample_seed is not None
            else Config.RANDOM_STATE
        )
        sampling_enabled = bool(
            self.train_sample_size is not None
            and int(self.train_sample_size) > 0
            and self.original_training_size is not None
            and int(self.train_sample_size) < int(self.original_training_size)
        )
        training_sample_size = (
            int(self.training_sample_info["actual"])
            if self.training_sample_info and "actual" in self.training_sample_info
            else (
                int(self.original_training_size)
                if self.original_training_size is not None
                else None
            )
        )
        return {
            "sampling_enabled": sampling_enabled,
            "training_sample_size": training_sample_size,
            "original_training_size": (
                int(self.original_training_size)
                if self.original_training_size is not None
                else None
            ),
            "training_sample_seed": sample_seed,
        }

    def run(self):
        X_train, y_train, X_val, y_val, X_test, y_test = self.load_processed_data()
        self.original_training_size = len(y_train)

        # Lightweight numeric cache: persist numeric numpy arrays as memmaps under artifact_dir
        # This avoids repeated DataFrame->numpy conversions in long runs and is memory-efficient.
        try:
            # Use a dedicated subfolder to avoid colliding with other artifacts
            if not self.artifact_dir:
                self.artifact_dir = os.path.join(self.processed_dir, "artifacts")
            os.makedirs(self.artifact_dir, exist_ok=True)

            X_train_arr = self._get_or_create_memmap("X_train", X_train.values if hasattr(X_train, "values") else X_train)
            y_train_arr = self._get_or_create_memmap("y_train", np.asarray(y_train).reshape(-1,))

            X_val_arr = self._get_or_create_memmap("X_val", X_val.values if hasattr(X_val, "values") else X_val)
            y_val_arr = self._get_or_create_memmap("y_val", np.asarray(y_val).reshape(-1,))

            X_test_arr = self._get_or_create_memmap("X_test", X_test.values if hasattr(X_test, "values") else X_test)
            y_test_arr = self._get_or_create_memmap("y_test", np.asarray(y_test).reshape(-1,))

            # Free DataFrame references to minimize peak memory usage
            del X_train, X_val, X_test
            del y_train, y_val, y_test

            X_train, y_train, X_val, y_val, X_test, y_test = (
                X_train_arr, y_train_arr, X_val_arr, y_val_arr, X_test_arr, y_test_arr
            )

            # If profile requests a training sample cap, create a small sampled memmap for training only
            if self.train_sample_size is not None and int(self.train_sample_size) > 0:
                try:
                    sample_size = int(self.train_sample_size)
                    seed = int(self.train_sample_seed) if self.train_sample_seed is not None else Config.RANDOM_STATE
                    if sample_size < len(y_train):
                        logger.info("FAST profile: sampling training set down to %d rows (seed=%s)", sample_size, seed)
                        X_sample, y_sample, actual = self.sample_train_dataset(X_train, y_train, sample_size, seed)
                        # Persist sampled memmaps separately to avoid overwriting full arrays
                        X_sample_mm = self._get_or_create_memmap("X_train_sample", X_sample)
                        y_sample_mm = self._get_or_create_memmap("y_train_sample", y_sample.reshape(-1,))
                        # Replace the training arrays with sampled memmaps for training
                        X_train, y_train = X_sample_mm, y_sample_mm
                        self.training_sample_info = {"requested": sample_size, "actual": actual}
                    else:
                        self.training_sample_info = {"requested": sample_size, "actual": len(y_train)}
                except Exception as exc:
                    logger.warning("Failed to apply training sampling: %s -- proceeding with full training set", exc)

        except Exception as exc:
            logger.warning("Could not create numeric memmap cache (falling back to in-memory DataFrames): %s", exc)

        for model_key in self.model_keys:
            self.results[model_key] = self._train_one(
                model_key, X_train, y_train, X_val, y_val, X_test, y_test
            )

        self._log_to_database()
        best = self._select_best_model()
        self._write_comparison_report(best)
        return self.results, best

    # --------------------------------------------------------
    # Best-model selection
    # --------------------------------------------------------
    def _select_best_model(self):
        completed = {
            k: v for k, v in self.results.items() if v["status"] == "completed"
        }
        if not completed:
            logger.error("No model completed training successfully -- cannot select a best model.")
            return None

        metric_name = Config.BEST_MODEL_SELECTION_METRIC
        best_key = max(completed, key=lambda k: completed[k]["metrics"].get(metric_name) or -1)
        best_result = completed[best_key]

        if self.dataset_name == "ciciot2023":
            best_dir_name = "best_model_2023"
        elif self.dataset_name == "ciciot2024":
            best_dir_name = "best_model_2024"
        elif self.dataset_name == "ciciot2025":
            best_dir_name = "best_model_2025"
        else:
            best_dir_name = "best_model"
        best_dir = os.path.join(Config.SAVED_MODELS_DIR, best_dir_name)
        if os.path.exists(best_dir):
            shutil.rmtree(best_dir)
        shutil.copytree(best_result["model_dir"], best_dir)

        metadata = {
            "model_key": best_result["model_key"],
            "display_name": best_result["display_name"],
            "selection_metric": metric_name,
            "selection_metric_value": best_result["metrics"][metric_name],
            "metrics": best_result["metrics"],
            "sampling": self._sampling_metadata(),
            "selected_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(os.path.join(best_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info(
            "Best model selected: %s (%s=%.4f) -> copied to %s",
            best_result["display_name"], metric_name,
            best_result["metrics"][metric_name], best_dir,
        )
        return metadata

    # --------------------------------------------------------
    # Comparison report
    # --------------------------------------------------------
    def _write_comparison_report(self, best_metadata):
        os.makedirs(Config.REPORTS_DIR, exist_ok=True)

        rows = []
        sampling = self._sampling_metadata()
        for model_key, result in self.results.items():
            row = {"model_key": model_key, "display_name": result["display_name"], "status": result["status"]}
            row.update(sampling)
            if result["status"] == "completed":
                m = result["metrics"]
                row.update({
                    "accuracy": m["accuracy"], "precision": m["precision"],
                    "recall": m["recall"], "f1_score": m["f1_score"],
                    "roc_auc": m["roc_auc"], "training_time_sec": m["training_time_sec"],
                    "prediction_time_ms": m["prediction_time_ms"],
                    "is_best_model": best_metadata is not None and best_metadata["model_key"] == model_key,
                })
            else:
                row["error_message"] = result.get("error_message")
            rows.append(row)

        if self.dataset_name == "ciciot2023":
            report_suffix = "_2023"
        elif self.dataset_name == "ciciot2024":
            report_suffix = "_2024"
        elif self.dataset_name == "ciciot2025":
            report_suffix = "_2025"
        else:
            report_suffix = ""
        report_df = pd.DataFrame(rows)
        csv_path = os.path.join(Config.REPORTS_DIR, f"model_comparison{report_suffix}.csv")
        report_df.to_csv(csv_path, index=False)

        json_path = os.path.join(Config.REPORTS_DIR, f"model_comparison{report_suffix}.json")
        report_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "best_model": best_metadata,
            "sampling": sampling,
            "results": rows,
        }
        with open(json_path, "w") as f:
            json.dump(report_payload, f, indent=2, default=str)

        # Keep a compatibility copy at the generic report names used by the legacy
        # dashboard/tests while retaining the per-year files used by the real-data
        # pipeline. This does not change the year-specific reports.
        generic_csv_path = os.path.join(Config.REPORTS_DIR, "model_comparison.csv")
        generic_json_path = os.path.join(Config.REPORTS_DIR, "model_comparison.json")
        if generic_csv_path != csv_path:
            report_df.to_csv(generic_csv_path, index=False)
        if generic_json_path != json_path:
            with open(generic_json_path, "w") as f:
                json.dump(report_payload, f, indent=2, default=str)

        logger.info("Comparison report written to %s and %s", csv_path, json_path)
        logger.info("Compatibility report written to %s and %s", generic_csv_path, generic_json_path)

    # --------------------------------------------------------
    # Optional: persist to the SQLite database (TrainingLogs /
    # ModelMetrics tables), if Flask-SQLAlchemy is available and
    # the app database has been initialized. Training still
    # succeeds and writes JSON/CSV reports even if this fails.
    # --------------------------------------------------------
    def _log_to_database(self):
        try:
            from flask import Flask
            from database import db, init_db, TrainingLog, ModelMetric, Report
        except ImportError:
            logger.info("Flask-SQLAlchemy not available -- skipping database logging.")
            return

        try:
            bootstrap_app = Flask(__name__)
            bootstrap_app.config.from_object(Config)
            Config.init_app(bootstrap_app)
            init_db(bootstrap_app)

            with bootstrap_app.app_context():
                for model_key, result in self.results.items():
                    log = TrainingLog(
                        model_key=model_key,
                        model_display_name=result["display_name"],
                        status=result["status"] if result["status"] != "skipped" else "failed",
                        completed_at=datetime.now(timezone.utc),
                        error_message=result.get("error_message"),
                    )
                    if result["status"] == "completed":
                        log.training_time_sec = result["metrics"]["training_time_sec"]
                    db.session.add(log)
                    db.session.flush()

                    if result["status"] == "completed":
                        m = result["metrics"]
                        metric_row = ModelMetric(
                            training_log_id=log.id,
                            accuracy=m["accuracy"], precision_score=m["precision"],
                            recall_score=m["recall"], f1_score=m["f1_score"],
                            roc_auc=m["roc_auc"], prediction_time_ms=m["prediction_time_ms"],
                        )
                        metric_row.set_confusion_matrix(m["confusion_matrix"])
                        db.session.add(metric_row)

                report_csv = Report(
                    report_type="CSV",
                    report_category="training",
                    filename="model_comparison.csv",
                    filepath=os.path.join(Config.REPORTS_DIR, "model_comparison.csv"),
                )

                report_json = Report(
                    report_type="JSON",
                    report_category="training",
                    filename="model_comparison.json",
                    filepath=os.path.join(Config.REPORTS_DIR, "model_comparison.json"),
                )

                db.session.add(report_csv)
                db.session.add(report_json)

                db.session.commit()
            logger.info("Training results logged to database.")
        except Exception as exc:
            logger.warning("Could not log training results to database: %s", exc)


def main():
    parser = argparse.ArgumentParser(description="Train and compare all IDS model architectures.")
    parser.add_argument(
        "--models", nargs="+", choices=list(Config.MODEL_REGISTRY.keys()), default=None,
        help="Subset of model keys to train (default: non-deep models).",
    )
    parser.add_argument(
        "--dataset",
        choices=["ciciot2022", "ciciot2023", "ciciot2024", "ciciot2025"],
        default="ciciot2023",
        help="Dataset to train on. Supported choices are ciciot2022, ciciot2023, ciciot2024, and ciciot2025.",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="Optional custom processed-data directory. Used for explicit dataset overrides.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Optional custom preprocessing artifact directory for the selected dataset.",
    )
    parser.add_argument(
        "--include-deep",
        action="store_true",
        help="Include deep hybrid models (CNN/LSTM/Transformer) in the training run. By default these heavy models are skipped unless explicitly requested.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="If a saved model artifact exists for a model key, skip retraining and reuse it (evaluate only).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force retraining even if saved model artifacts exist (overrides --resume).",
    )
    parser.add_argument(
        "--skip-deep", action="store_true",
        help="Skip TensorFlow-based hybrid models (train only Random Forest + XGBoost).",
    )
    parser.add_argument(
        "--profile",
        choices=["full", "fast"],
        default="full",
        help="Training profile. 'full' trains the standard model set, while 'fast' restricts to Random Forest + XGBoost and can optionally cap the training set.",
    )
    parser.add_argument(
        "--train-sample-size",
        type=int,
        default=None,
        help="Optional training-set cap used only for the training split. Keeps validation/test untouched and preserves class distribution with a fixed seed.",
    )
    parser.add_argument(
        "--train-sample-seed",
        type=int,
        default=None,
        help="Random seed used when sampling the training set for fast-profile or capped training runs.",
    )
    args = parser.parse_args()

    # Determine whether to include deep models
    include_deep = bool(args.include_deep) and not bool(args.skip_deep)
    # If user provided explicit model_keys, use them; otherwise let the orchestrator pick defaults based on include_deep
    model_keys = args.models if args.models else None
    resume = bool(args.resume) and not bool(args.force)

    orchestrator = TrainingOrchestrator(
        model_keys=model_keys,
        dataset_name=args.dataset,
        processed_dir=args.processed_dir,
        artifact_dir=args.artifact_dir,
        include_deep=include_deep,
        resume=resume,
        profile=args.profile,
        train_sample_size=args.train_sample_size,
        train_sample_seed=args.train_sample_seed,
    )
    results, best = orchestrator.run()

    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    for model_key, result in results.items():
        if result["status"] == "completed":
            m = result["metrics"]
            print(
                f"  [OK]      {result['display_name']:<25} "
                f"acc={m['accuracy']:.4f} f1={m['f1_score']:.4f} "
                f"roc_auc={m['roc_auc']} train={m['training_time_sec']:.2f}s"
            )
        elif result["status"] == "skipped":
            print(f"  [SKIPPED] {result['display_name']:<25} {result['error_message']}")
        else:
            print(f"  [FAILED]  {result['display_name']:<25} {result['error_message']}")

    if best:
        print("-" * 60)
        print(f"BEST MODEL: {best['display_name']} "
              f"({best['selection_metric']}={best['selection_metric_value']:.4f})")
    print("=" * 60)


if __name__ == "__main__":
    main()