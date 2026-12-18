"""Custom compact VGG-like CNN trained entirely from scratch (no pretrained weights)."""

from typing import Any, Dict, Tuple

import keras
from keras import layers


def build_custom_cnn(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    model_cfg: Dict[str, Any],
) -> keras.Model:
    """Build a 4-block VGG-style CNN with BatchNorm, ReLU, MaxPool, Dropout, and GAP.

    All weights are initialized from scratch (no pretrained backbone or weights).
    """
    if model_cfg.get("pretrained", False):
        raise ValueError("Pretrained weights are prohibited; model.pretrained must be false.")

    inputs = keras.Input(shape=input_shape, name="image_input")
    x = inputs

    conv_blocks = model_cfg["conv_blocks"]
    for block_idx, block in enumerate(conv_blocks, start=1):
        filters = int(block["filters"])
        num_layers = int(block["layers"])
        dropout_rate = float(block["dropout"])

        for layer_idx in range(1, num_layers + 1):
            x = layers.Conv2D(
                filters=filters,
                kernel_size=(3, 3),
                padding="same",
                use_bias=False,
                kernel_initializer="he_normal",
                name=f"block{block_idx}_conv{layer_idx}",
            )(x)
            x = layers.BatchNormalization(name=f"block{block_idx}_bn{layer_idx}")(x)
            x = layers.ReLU(name=f"block{block_idx}_relu{layer_idx}")(x)

        x = layers.MaxPooling2D(pool_size=(2, 2), name=f"block{block_idx}_pool")(x)
        if dropout_rate > 0.0:
            x = layers.Dropout(rate=dropout_rate, name=f"block{block_idx}_drop")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(
        units=int(model_cfg["dense_units"]),
        activation="relu",
        kernel_initializer="he_normal",
        name="head_dense",
    )(x)
    head_dropout = float(model_cfg["head_dropout"])
    if head_dropout > 0.0:
        x = layers.Dropout(rate=head_dropout, name="head_drop")(x)

    outputs = layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="predictions",
    )(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="flower_custom_cnn")


def compile_custom_cnn(model: keras.Model, learning_rate: float) -> keras.Model:
    """Compile the custom CNN with Adam and sparse categorical cross-entropy."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_model_parameter_counts(model: keras.Model) -> Dict[str, int]:
    """Return total, trainable, and non-trainable parameter counts."""
    trainable = int(sum(int(w.shape.num_elements()) for w in model.trainable_weights))
    non_trainable = int(sum(int(w.shape.num_elements()) for w in model.non_trainable_weights))
    return {
        "total_params": trainable + non_trainable,
        "trainable_params": trainable,
        "non_trainable_params": non_trainable,
    }
