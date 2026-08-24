"""
models/hybrid_base.py
==========================================================
Shared implementation for every "deep feature extractor + classical
classifier head" hybrid model: CNN+RF, LSTM+RF, CNN+XGBoost, and
Transformer+XGBoost.

Rather than duplicating the train/predict/save/load logic four
times, `DeepHybridModel` implements it once, parameterized by:
    - `extractor_builder`: one of the functions in
      models/deep_feature_extractors.py (build_cnn_extractor,
      build_lstm_extractor, build_transformer_extractor)
    - `head_type`: "random_forest" or "xgboost"

Pipeline:
    1. Train a small deep network end-to-end (softmax classifier)
       on the processed feature vector reshaped into a pseudo-
       sequence, with early stopping on validation loss.
    2. Chop off the classification head, keeping the network up to
       its "embedding" layer -> this becomes the feature extractor.
    3. Run every split (train/val/test) through the extractor to
       get fixed-length learned embeddings.
    4. Fit the classical head (Random Forest or XGBoost) on the
       training embeddings; predictions at inference time also go
       through the extractor first, then the head.
==========================================================
"""

import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from config import Config
from models.base_model import BaseModel, require_package
from models.deep_feature_extractors import compute_binary_class_weights
from utils.logger import get_logger

logger = get_logger(__name__)


class DeepHybridModel(BaseModel):

    def __init__(
        self, model_key, display_name, num_classes,
        extractor_builder, head_type: str,
        epochs: int = 5, batch_size: int = 512, patience: int = 1,
        head_hyperparams: dict = None,
    ):
        super().__init__(model_key=model_key, display_name=display_name, num_classes=num_classes)
        self.extractor_builder = extractor_builder
        self.head_type = head_type
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.head_hyperparams = head_hyperparams or {}

        self.training_model = None     # full deep net (used only during training)
        self.embedding_model = None    # deep net truncated to the embedding layer
        self.input_dim = None


    # --------------------------------------------------------
    @staticmethod
    def _reshape(X) -> np.ndarray:
        X = np.asarray(X, dtype="float32")
        return X.reshape((X.shape[0], X.shape[1], 1))

    def _build_head(self):
        if self.head_type == "random_forest":
            params = {
                "n_estimators": self.head_hyperparams.get("n_estimators", 100),
                "max_depth": self.head_hyperparams.get("max_depth", 15),
                "class_weight": "balanced",
                "random_state": Config.RANDOM_STATE,
                "n_jobs": -1,
            }
            return RandomForestClassifier(**params)

        if self.head_type == "xgboost":
            xgboost = require_package("xgboost")
            params = {
                "n_estimators": self.head_hyperparams.get("n_estimators", 100),
                "max_depth": self.head_hyperparams.get("max_depth", 4),
                "learning_rate": self.head_hyperparams.get("learning_rate", 0.1),
                "objective": "multi:softprob",
                "num_class": self.num_classes,
                "eval_metric": "mlogloss",
                "random_state": Config.RANDOM_STATE,
                "n_jobs": -1,
            }
            return xgboost.XGBClassifier(**params)

        raise ValueError(f"Unknown head_type: {self.head_type}")

    # --------------------------------------------------------
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        require_package("tensorflow")
        from tensorflow.keras.callbacks import EarlyStopping

        self.input_dim = X_train.shape[1]
        y_train_arr = np.asarray(y_train)

        logger.info(
            "Training deep feature extractor for %s (epochs=%d, batch_size=%d)",
            self.display_name, self.epochs, self.batch_size,
        )
        self.training_model, self.embedding_model = self.extractor_builder(
            self.input_dim, self.num_classes
        )

        X_train_seq = self._reshape(X_train)
        callbacks = []
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (self._reshape(X_val), np.asarray(y_val))
            callbacks.append(
                EarlyStopping(monitor="val_loss", patience=self.patience, restore_best_weights=True)
            )

        fit_kwargs = {
            "validation_data": validation_data,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "callbacks": callbacks,
            "verbose": 0,
        }
        if self.num_classes == 2:
            class_weights = compute_binary_class_weights(y_train_arr)
            if class_weights is not None:
                fit_kwargs["class_weight"] = class_weights
                logger.info("Using binary class weights for %s: %s", self.display_name, class_weights)

        self.training_model.fit(
            X_train_seq, y_train_arr,
            **fit_kwargs,
        )

        logger.info("Extracting embeddings and training %s head", self.head_type)
        train_embeddings = self.embedding_model.predict(
            X_train_seq,
            batch_size=2048,
            verbose=0,
        )

        self.model = self._build_head()
        self.model.fit(train_embeddings, y_train_arr)

        return self

    def _embed(self, X) -> np.ndarray:
        X_seq = self._reshape(X)

        return self.embedding_model.predict(
            X_seq,
            batch_size=2048,
            verbose=0,
        )

    def predict(self, X) -> np.ndarray:
        return self.model.predict(self._embed(X))

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(self._embed(X))

    # --------------------------------------------------------
    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        self.embedding_model.save(os.path.join(directory, "embedding_model.keras"))

        if self.head_type == "random_forest":
            joblib.dump(self.model, os.path.join(directory, "head_model.pkl"))
        else:
            self.model.save_model(os.path.join(directory, "head_model.json"))

        joblib.dump(
            {
                "head_type": self.head_type,
                "input_dim": self.input_dim,
                "num_classes": self.num_classes,
                "head_hyperparams": self.head_hyperparams,
            },
            os.path.join(directory, "meta.pkl"),
        )
        logger.info("Saved %s to %s", self.display_name, directory)

    def load(self, directory: str) -> None:
        require_package("tensorflow")
        from tensorflow.keras.models import load_model

        meta = joblib.load(os.path.join(directory, "meta.pkl"))
        self.head_type = meta["head_type"]
        self.input_dim = meta["input_dim"]
        self.num_classes = meta["num_classes"]
        self.head_hyperparams = meta["head_hyperparams"]

        self.embedding_model = load_model(os.path.join(directory, "embedding_model.keras"))

        if self.head_type == "random_forest":
            self.model = joblib.load(os.path.join(directory, "head_model.pkl"))
        else:
            xgboost = require_package("xgboost")
            self.model = xgboost.XGBClassifier()
            self.model.load_model(os.path.join(directory, "head_model.json"))

        logger.info("Loaded %s from %s", self.display_name, directory)