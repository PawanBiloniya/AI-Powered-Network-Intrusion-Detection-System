"""
models/xgboost_model.py
==========================================================
XGBoost classifier -- Model #2 of the 6-model comparison suite.
A gradient-boosted tree ensemble, typically the strongest
"classical ML" baseline for tabular intrusion-detection data.

XGBoost is an optional heavy dependency -- if it is not installed,
`fit()` raises a clear, actionable ImportError (see
`models.base_model.require_package`) rather than failing deep
inside training with an opaque stack trace.
==========================================================
"""

import os

import joblib
import numpy as np

from config import Config
from models.base_model import BaseModel, require_package
from utils.logger import get_logger

logger = get_logger(__name__)


class XGBoostModel(BaseModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="xgboost",
            display_name="XGBoost",
            num_classes=num_classes,
        )
        self.hyperparams = {
            "n_estimators": hyperparams.get("n_estimators", 100),
            "max_depth": hyperparams.get("max_depth", 4),
            "learning_rate": hyperparams.get("learning_rate", 0.15),
            "subsample": hyperparams.get("subsample", 0.8),
            "colsample_bytree": hyperparams.get("colsample_bytree", 0.8),
            "tree_method": "hist",
            "max_bin": 256,
            "objective": "multi:softprob",
            "num_class": num_classes,
            "eval_metric": "mlogloss",
            "random_state": Config.RANDOM_STATE,
            "n_jobs": -1,
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        xgboost = require_package("xgboost")
        y_train_arr = np.asarray(y_train)

        if self.num_classes == 2 and y_train_arr.size > 0:
            positive_class = int(np.unique(y_train_arr).max())
            negative_count = np.sum(y_train_arr == np.unique(y_train_arr).min())
            positive_count = np.sum(y_train_arr == positive_class)
            if positive_count > 0:
                self.hyperparams["scale_pos_weight"] = float(negative_count / positive_count)
                logger.info(
                    "Using XGBoost binary weight scale_pos_weight=%.4f for labels %s",
                    self.hyperparams["scale_pos_weight"],
                    np.unique(y_train_arr),
                )

        logger.info("Training XGBoostModel with params: %s", self.hyperparams)

        self.model = xgboost.XGBClassifier(**self.hyperparams)

        eval_set = [(X_val, y_val)] if X_val is not None and y_val is not None else None
        fit_kwargs = {"verbose": False}
        if eval_set is not None:
            fit_kwargs["eval_set"] = eval_set

        self.model.fit(X_train, y_train_arr, **fit_kwargs)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        self.model.save_model(os.path.join(directory, "model.json"))
        joblib.dump(self.hyperparams, os.path.join(directory, "hyperparams.pkl"))
        logger.info("Saved XGBoostModel to %s", directory)

    def load(self, directory: str) -> None:
        xgboost = require_package("xgboost")
        self.hyperparams = joblib.load(os.path.join(directory, "hyperparams.pkl"))
        self.model = xgboost.XGBClassifier(**self.hyperparams)
        self.model.load_model(os.path.join(directory, "model.json"))
        logger.info("Loaded XGBoostModel from %s", directory)