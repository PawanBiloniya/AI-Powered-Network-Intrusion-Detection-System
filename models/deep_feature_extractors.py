"""
models/deep_feature_extractors.py
==========================================================
Shared TensorFlow/Keras architecture builders for the four hybrid
models (CNN+RF, LSTM+RF, CNN+XGBoost, Transformer+XGBoost).

Each builder returns a pair:
    (training_model, embedding_model)

`training_model` is a full end-to-end classifier (deep network ->
softmax over the 8 attack classes) that is trained briefly on the
processed tabular features (reshaped into a pseudo-sequence of the
selected features) purely so the network learns a useful internal
representation.

`embedding_model` shares the trained weights up to (and including)
the named "embedding" Dense layer, with the classification head
removed. Its output -- a fixed-length learned embedding vector per
sample -- is what actually feeds the downstream Random
Forest / XGBoost classifier in the hybrid models. This is the
standard "deep feature extraction + classical classifier head"
pattern used throughout the IDS literature this project is based
on (see the project synopsis).
TensorFlow is an optional heavy dependency; every builder here
raises a clear ImportError via `require_package` if it is missing,
rather than failing deep inside a training run.
==========================================================
"""

import numpy as np

from models.base_model import require_package


def _get_tf():
    tf = require_package("tensorflow")
    return tf


def compute_binary_class_weights(y_true) -> dict[int, float] | None:
    """Returns class weights for imbalanced binary tasks without leaking across splits."""
    y_true = np.asarray(y_true)
    if y_true.size == 0:
        return None
    classes, counts = np.unique(y_true, return_counts=True)
    if len(classes) != 2:
        return None
    total = counts.sum()
    weights = {
        int(cls): float(total / (len(classes) * count))
        for cls, count in zip(classes, counts)
    }
    return weights


def build_cnn_extractor(input_dim: int, num_classes: int, embedding_dim: int = 64):
    """
    1D CNN over the feature vector treated as a length-`input_dim`
    sequence with 1 channel. Good at picking up local patterns
    among adjacent (correlated) engineered features.
    """
    tf = _get_tf()
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_dim, 1), name="input")
    x = layers.Conv1D(16, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2, padding="same")(x)
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    embedding = layers.Dense(embedding_dim, activation="relu", name="embedding")(x)
    x = layers.Dropout(0.3)(embedding)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    training_model = models.Model(inputs, outputs, name="cnn_classifier")
    training_model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    embedding_model = models.Model(inputs, embedding, name="cnn_embedding")
    return training_model, embedding_model


def build_lstm_extractor(input_dim: int, num_classes: int, embedding_dim: int = 64):
    """
    Stacked LSTM over the feature vector treated as a sequence.
    Captures ordered/positional dependencies among features (e.g.
    the relative influence of earlier vs. later engineered
    statistics), analogous to how LSTMs capture temporal flow
    dependencies in true packet-sequence IDS literature.
    """
    tf = _get_tf()
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_dim, 1), name="input")
    x = layers.LSTM(32, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(16)(x)
    embedding = layers.Dense(embedding_dim, activation="relu", name="embedding")(x)
    x = layers.Dropout(0.3)(embedding)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    training_model = models.Model(inputs, outputs, name="lstm_classifier")
    training_model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    embedding_model = models.Model(inputs, embedding, name="lstm_embedding")
    return training_model, embedding_model


def build_transformer_extractor(
    input_dim: int, num_classes: int, embedding_dim: int = 32,
    num_heads: int = 2, key_dim: int = 8, ff_dim: int = 64,
):
    """
    A compact Transformer encoder block (multi-head self-attention
    + feed-forward, both with residual connections and layer
    normalization) applied over the feature vector. Self-attention
    lets the model learn which engineered features are jointly
    informative regardless of their position, which is the
    strongest-performing architecture in the project synopsis.
    """
    tf = _get_tf()
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_dim, 1), name="input")

    # Project each scalar feature into a small embedding so
    # multi-head attention has enough representational capacity.
    x = layers.Dense(key_dim, name="feature_projection")(inputs)

    # -- Transformer encoder block --
    attn_output = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim, name="self_attention"
    )(x, x)
    x = layers.Add()([x, attn_output])
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(key_dim)(ff)
    x = layers.Add()([x, ff])
    x = layers.LayerNormalization(epsilon=1e-6)(x)

    x = layers.GlobalAveragePooling1D()(x)
    embedding = layers.Dense(embedding_dim, activation="relu", name="embedding")(x)
    x = layers.Dropout(0.3)(embedding)
    outputs = layers.Dense(num_classes, activation="softmax", name="classifier")(x)

    training_model = models.Model(inputs, outputs, name="transformer_classifier")
    training_model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    embedding_model = models.Model(inputs, embedding, name="transformer_embedding")
    return training_model, embedding_model

def build_gru_extractor(input_dim: int, num_classes: int, embedding_dim: int = 64):
    tf = _get_tf()
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_dim, 1), name="input")

    x = layers.GRU(
        32, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    x = layers.GRU(16)(x)

    embedding = layers.Dense(
        embedding_dim,
        activation="relu",
        name="embedding"
    )(x)

    x = layers.Dropout(0.3)(embedding)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="classifier"
    )(x)

    training_model = models.Model(
        inputs,
        outputs,
        name="gru_classifier"
    )

    training_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    embedding_model = models.Model(
        inputs,
        embedding,
        name="gru_embedding"
    )

    return training_model, embedding_model

def build_cnn_gru_extractor(input_dim: int, num_classes: int, embedding_dim: int = 64):
    tf = _get_tf()
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_dim, 1), name="input")

    # CNN Block
    x = layers.Conv1D(
        16,
        kernel_size=3,
        padding="same",
        activation="relu"
    )(inputs)

    x = layers.BatchNormalization()(x)

    x = layers.MaxPooling1D(
        pool_size=2,
        padding="same"
    )(x)

    # GRU Block
    x = layers.GRU(32)(x)

    # Embedding
    embedding = layers.Dense(
        embedding_dim,
        activation="relu",
        name="embedding"
    )(x)

    x = layers.Dropout(0.3)(embedding)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
        name="classifier"
    )(x)

    training_model = models.Model(
        inputs,
        outputs,
        name="cnn_gru_classifier"
    )

    training_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    embedding_model = models.Model(
        inputs,
        embedding,
        name="cnn_gru_embedding"
    )

    return training_model, embedding_model
