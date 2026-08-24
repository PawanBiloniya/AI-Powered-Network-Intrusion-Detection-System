"""
models/cnn_xgboost_model.py
==========================================================
CNN + XGBoost hybrid -- Model #5 of the 6-model suite.

Same CNN feature extractor as CNN+Random Forest, but with an
XGBoost gradient-boosted classifier as the head instead of a
Random Forest -- typically yields a modest accuracy edge over
CNN+RF at the cost of longer training time. See
models/hybrid_base.py for the shared pipeline and
models/deep_feature_extractors.py for the CNN architecture.
==========================================================
"""

from models.deep_feature_extractors import build_cnn_extractor
from models.hybrid_base import DeepHybridModel


class CNNXGBoostModel(DeepHybridModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="cnn_xgboost",
            display_name="CNN + XGBoost",
            num_classes=num_classes,
            extractor_builder=build_cnn_extractor,
            head_type="xgboost",
            epochs=hyperparams.get("epochs", 15),
            batch_size=hyperparams.get("batch_size", 64),
            patience=hyperparams.get("patience", 3),
            head_hyperparams=hyperparams.get("head_hyperparams"),
        )
