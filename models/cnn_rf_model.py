"""
models/cnn_rf_model.py
==========================================================
CNN + Random Forest hybrid -- Model #3 of the 6-model suite.

A 1D CNN learns a compact embedding from the feature vector,
capturing local correlations among adjacent engineered features;
a Random Forest is then trained on those learned embeddings as
the final classifier. See models/hybrid_base.py for the shared
training/inference pipeline and models/deep_feature_extractors.py
for the CNN architecture itself.
==========================================================
"""

from models.deep_feature_extractors import build_cnn_extractor
from models.hybrid_base import DeepHybridModel


class CNNRandomForestModel(DeepHybridModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="cnn_rf",
            display_name="CNN + Random Forest",
            num_classes=num_classes,
            extractor_builder=build_cnn_extractor,
            head_type="random_forest",
            epochs=hyperparams.get("epochs", 15),
            batch_size=hyperparams.get("batch_size", 64),
            patience=hyperparams.get("patience", 3),
            head_hyperparams=hyperparams.get("head_hyperparams"),
        )
