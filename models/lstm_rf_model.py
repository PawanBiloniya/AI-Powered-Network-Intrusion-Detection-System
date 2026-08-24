"""
models/lstm_rf_model.py
==========================================================
LSTM + Random Forest hybrid -- Model #4 of the 6-model suite.

A stacked LSTM learns a compact embedding from the feature vector
treated as a sequence, capturing positional/ordered dependencies
among engineered features; a Random Forest is then trained on
those learned embeddings as the final classifier. See
models/hybrid_base.py for the shared training/inference pipeline
and models/deep_feature_extractors.py for the LSTM architecture.
==========================================================
"""

from models.deep_feature_extractors import build_lstm_extractor
from models.hybrid_base import DeepHybridModel


class LSTMRandomForestModel(DeepHybridModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="lstm_rf",
            display_name="LSTM + Random Forest",
            num_classes=num_classes,
            extractor_builder=build_lstm_extractor,
            head_type="random_forest",
            epochs=hyperparams.get("epochs", 15),
            batch_size=hyperparams.get("batch_size", 64),
            patience=hyperparams.get("patience", 3),
            head_hyperparams=hyperparams.get("head_hyperparams"),
        )
