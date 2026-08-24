"""
models/transformer_xgboost_model.py
==========================================================
Transformer + XGBoost hybrid -- Model #6 of the 6-model suite,
and the primary/flagship architecture for this project.

A compact Transformer encoder (multi-head self-attention +
feed-forward, with residual connections and layer normalization)
learns which engineered features are jointly informative
regardless of their position in the feature vector; an XGBoost
classifier is then trained on the resulting embeddings. See
models/hybrid_base.py for the shared pipeline and
models/deep_feature_extractors.py for the Transformer encoder
architecture itself.
==========================================================
"""

from models.deep_feature_extractors import build_transformer_extractor
from models.hybrid_base import DeepHybridModel


class TransformerXGBoostModel(DeepHybridModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="transformer_xgboost",
            display_name="Transformer + XGBoost",
            num_classes=num_classes,
            extractor_builder=build_transformer_extractor,
            head_type="xgboost",
            epochs=hyperparams.get("epochs", 8),
            batch_size=hyperparams.get("batch_size", 256),
            patience=hyperparams.get("patience", 2),
            head_hyperparams=hyperparams.get("head_hyperparams"),
        )
