"""
models/random_forest_model.py
==========================================================
Random Forest classifier -- Model #1 of the 6-model comparison
suite. Serves as a strong, fast, highly-interpretable ensemble
baseline that every other architecture is measured against.
==========================================================
"""

import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import Config
from models.base_model import BaseModel
from utils.logger import get_logger

logger = get_logger(__name__)


class RandomForestModel(BaseModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="random_forest",
            display_name="Random Forest",
            num_classes=num_classes,
        )
        self.hyperparams = {
            "n_estimators": hyperparams.get("n_estimators", 300),
            "max_depth": hyperparams.get("max_depth", 20),
            "min_samples_split": hyperparams.get("min_samples_split", 4),
            "min_samples_leaf": hyperparams.get("min_samples_leaf", 2),
            "class_weight": hyperparams.get("class_weight", "balanced"),
            "random_state": Config.RANDOM_STATE,
            "n_jobs": -1,
        }

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        logger.info("Training RandomForestModel with params: %s", self.hyperparams)
        self.model = RandomForestClassifier(**self.hyperparams)
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self.model, os.path.join(directory, "model.pkl"))
        joblib.dump(self.hyperparams, os.path.join(directory, "hyperparams.pkl"))
        logger.info("Saved RandomForestModel to %s", directory)

    def load(self, directory: str) -> None:
        self.model = joblib.load(os.path.join(directory, "model.pkl"))
        self.hyperparams = joblib.load(os.path.join(directory, "hyperparams.pkl"))
        logger.info("Loaded RandomForestModel from %s", directory)
