"""
models/base_model.py
==========================================================
Abstract base class for every candidate model architecture in
the AI_IDS project (Random Forest, XGBoost, CNN+RF, LSTM+RF,
CNN+XGBoost, Transformer+XGBoost).

Every concrete model subclasses `BaseModel` and implements:
    - fit(X_train, y_train, X_val, y_val)
    - predict(X)
    - predict_proba(X)
    - save(directory)
    - load(directory)

`train_model.py` treats every model polymorphically through this
interface, so the training/comparison orchestrator does not need
to know anything architecture-specific.

`BaseModel.compute_metrics` is a shared static helper used by every
subclass (and by train_model.py) to produce the exact same metric
suite -- Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
-- for a fair, apples-to-apples comparison.
==========================================================
"""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

from utils.logger import get_logger

logger = get_logger(__name__)


def require_package(package_name: str, pip_name: str = None):
    """
    Attempts to import `package_name` and returns the module, or
    raises a clear, actionable ImportError if it is not installed.
    Used by models that depend on optional heavy dependencies
    (TensorFlow, XGBoost) so a missing dependency fails with a
    helpful message instead of a bare ModuleNotFoundError deep in
    a training run.
    """
    import importlib

    pip_name = pip_name or package_name
    try:
        return importlib.import_module(package_name)
    except ImportError as exc:
        raise ImportError(
            f"'{package_name}' is required for this model but is not installed. "
            f"Run: pip install {pip_name} --break-system-packages "
            f"(or simply `pip install -r requirements.txt`)."
        ) from exc


class BaseModel(ABC):
    """
    Common interface + shared evaluation logic for every candidate
    IDS classifier.
    """

    def __init__(self, model_key: str, display_name: str, num_classes: int):
        self.model_key = model_key
        self.display_name = display_name
        self.num_classes = num_classes
        self.model = None  # concrete subclasses attach their fitted estimator(s) here

    @staticmethod
    def compute_class_weight_map(y_true) -> dict[int, float] | None:
        """Returns a {class_index: weight} map for imbalanced binary or multiclass training."""
        y_true = np.asarray(y_true)
        if y_true.size == 0:
            return None
        classes, counts = np.unique(y_true, return_counts=True)
        if len(classes) <= 1:
            return None
        total = counts.sum()
        per_class = {int(cls): float(total / (len(classes) * count)) for cls, count in zip(classes, counts)}
        return per_class

    @staticmethod
    def compute_scale_pos_weight(y_true) -> float | None:
        """Returns XGBoost-friendly binary positive-class weight for imbalanced labels."""
        y_true = np.asarray(y_true)
        if y_true.size == 0:
            return None
        classes = np.unique(y_true)
        if len(classes) != 2:
            return None
        neg_count = np.sum(y_true == classes.min())
        pos_count = np.sum(y_true == classes.max())
        if pos_count == 0:
            return None
        return float(neg_count / pos_count)

    # ------------------------------------------------------------
    # Interface every subclass must implement
    # ------------------------------------------------------------
    @abstractmethod
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Trains the model. Must set self.model (and any auxiliary
        components, e.g. a feature-extractor network) on the instance."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X) -> np.ndarray:
        """Returns hard class-label predictions, shape (n_samples,)."""
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, X) -> np.ndarray:
        """Returns class probability estimates, shape (n_samples, num_classes)."""
        raise NotImplementedError

    @abstractmethod
    def save(self, directory: str) -> None:
        """Persists every artifact needed to fully restore this model."""
        raise NotImplementedError

    @abstractmethod
    def load(self, directory: str) -> None:
        """Restores a previously saved model from `directory`."""
        raise NotImplementedError

    # ------------------------------------------------------------
    # Shared evaluation logic
    # ------------------------------------------------------------
    @staticmethod
    def _prepare_classification_labels(y_true, y_pred, num_classes: int):
        """Converts probability matrices / one-hot arrays into 1D class labels where sklearn expects them."""
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred)

        if y_pred.ndim > 1:
            if y_pred.shape[1] == 1:
                y_pred = y_pred.reshape(-1)
            else:
                y_pred = np.argmax(y_pred, axis=1)
        elif y_pred.ndim == 1 and y_pred.size == y_true.size and num_classes == 2:
            y_pred = (y_pred >= 0.5).astype(int)

        return y_true, y_pred.astype(int)

    @staticmethod
    def compute_metrics(y_true, y_pred, y_proba, num_classes: int) -> dict:
        """
        Computes the full evaluation metric suite required by the
        project spec. All averages use "weighted" to properly
        account for the imbalanced 8-class attack taxonomy.
        """
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred)
        y_true, y_pred = BaseModel._prepare_classification_labels(y_true, y_pred, num_classes)

        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        }

        try:
            if num_classes == 2:
                score_matrix = np.asarray(y_proba)
                if score_matrix.ndim == 1:
                    positive_scores = score_matrix
                else:
                    positive_scores = score_matrix[:, 1] if score_matrix.shape[1] >= 2 else score_matrix[:, 0]
                metrics["roc_auc"] = float(roc_auc_score(y_true, positive_scores))
            else:
                labels = list(range(num_classes))
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_true, y_proba, multi_class="ovr", average="weighted", labels=labels
                    )
                )
        except (ValueError, TypeError) as exc:
            logger.warning("Could not compute ROC-AUC (%s); defaulting to None", exc)
            metrics["roc_auc"] = None

        # Macro-averaged one-vs-rest ROC curve: each class gets its
        # own fpr/tpr curve (one-vs-rest), interpolated onto a shared
        # 50-point FPR grid, then averaged into a single curve. This
        # keeps the stored artifact small (one curve, not num_classes
        # curves) while still giving the dashboard/report a real,
        # non-trivial ROC curve to plot -- not just the scalar AUC.
        try:
            fpr_grid = np.linspace(0.0, 1.0, 50)
            interpolated_tprs = []
            if num_classes == 2:
                positive_scores = np.asarray(y_proba)
                if positive_scores.ndim == 1:
                    positive_scores = np.column_stack([1.0 - positive_scores, positive_scores])
                if positive_scores.shape[1] >= 2:
                    positive_scores = positive_scores[:, 1]
                fpr, tpr, _ = roc_curve(y_true.astype(int), positive_scores)
                interpolated_tprs.append(np.interp(fpr_grid, fpr, tpr))
            else:
                y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))
                for class_idx in range(num_classes):
                    if y_true_bin[:, class_idx].sum() == 0:
                        continue  # class absent from this test split -- skip, can't compute a curve
                    fpr, tpr, _ = roc_curve(y_true_bin[:, class_idx], y_proba[:, class_idx])
                    interpolated_tprs.append(np.interp(fpr_grid, fpr, tpr))

            mean_tpr = np.mean(interpolated_tprs, axis=0) if interpolated_tprs else np.zeros_like(fpr_grid)
            metrics["roc_curve"] = {"fpr": fpr_grid.tolist(), "tpr": mean_tpr.tolist()}
        except (ValueError, TypeError, IndexError) as exc:
            logger.warning("Could not compute ROC curve (%s); defaulting to None", exc)
            metrics["roc_curve"] = None

        cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
        metrics["confusion_matrix"] = cm.tolist()

        return metrics

    def evaluate(self, X_test, y_test) -> dict:
        """
        Convenience wrapper: predicts on X_test and computes the
        metric suite against y_test. Does NOT measure timing --
        train_model.py measures training/prediction time separately
        so timing reflects the orchestrator's own wall-clock calls.
        """
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        return self.compute_metrics(y_test, y_pred, y_proba, self.num_classes)

    def __repr__(self):
        return f"<{self.__class__.__name__} key='{self.model_key}'>"
