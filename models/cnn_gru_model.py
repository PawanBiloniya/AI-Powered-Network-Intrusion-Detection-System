"""
CNN + GRU + Random Forest Hybrid Model
"""

from models.deep_feature_extractors import build_cnn_gru_extractor
from models.hybrid_base import DeepHybridModel


class CNNGRURandomForestModel(DeepHybridModel):

    def __init__(self, num_classes: int, **hyperparams):
        super().__init__(
            model_key="cnn_gru",
            display_name="CNN + GRU + Random Forest",
            num_classes=num_classes,
            extractor_builder=build_cnn_gru_extractor,
            head_type="random_forest",
            epochs=hyperparams.get("epochs", 15),
            batch_size=hyperparams.get("batch_size", 64),
            patience=hyperparams.get("patience", 3),
            head_hyperparams=hyperparams.get("head_hyperparams"),
        )