"""Baseline CNN for EuroSAT land-use classification (Phase 2).

The baseline is intentionally plain (no Dropout, no BatchNorm) so that Phase 3
can measure what those additions bring.
"""

import os

# Keras 3 supports several backends. Choose one BEFORE importing keras.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import keras
from keras import layers

# ---------------------------------------------------------------- constants
INPUT_SHAPE = (64, 64, 3)                    # Phase 1 images: 64x64 RGB, channels-last
NUM_CLASSES = 10                             # AnnualCrop ... SeaLake
LOSS = "sparse_categorical_crossentropy"     # labels are integers 0-9 (not one-hot)


# ------------------------------------------------------------- architecture
def build_baseline_cnn():
    """Return the (uncompiled) baseline CNN.

    Three Conv -> ReLU -> MaxPool blocks (32, 64, 128 filters), then
    Flatten -> Dense(128) -> Dense(10, softmax). 1,143,242 parameters.
    """
    inputs = keras.Input(shape=INPUT_SHAPE)

    # Block 1: low-level patterns (edges, colours)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D(2)(x)            # 64x64 -> 32x32

    # Block 2: textures
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)            # 32x32 -> 16x16

    # Block 3: larger structures (fields, roads, buildings)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)            # 16x16 -> 8x8

    # Decision layers
    x = layers.Flatten()(x)                  # 8 * 8 * 128 = 8192 features
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)   # class probabilities

    return keras.Model(inputs, outputs, name="baseline_cnn")


# ------------------------------------------------------- model + loss + optimizer
def Create_Model(optimizer_name="Adam", learning_rate=0.001, build_fn=None, **optimizer_kwargs):
    """Build a fresh network and compile it with the requested optimizer.

    Keras counterpart of the PyTorch pattern
    ``getattr(torch.optim, name)(model.parameters(), lr=...)``.

    Parameters
    ----------
    optimizer_name : str
        Class name inside ``keras.optimizers`` (e.g. "SGD", "RMSprop", "Adam", "AdamW").
    learning_rate : float
        Learning rate (same value for every optimizer for a fair comparison).
    build_fn : callable or None
        Zero-argument function that returns an UNCOMPILED ``keras.Model``. ``None`` (default) builds
        the baseline CNN, so later phases can pass their own architecture (Dropout, BatchNorm, other
        filter counts) and reuse the same optimizer / loss setup. Use ``functools.partial`` or a
        lambda to fix architecture arguments, e.g. ``lambda: build_cnn(dropout=0.3)``.
    **optimizer_kwargs
        Extra optimizer arguments, e.g. ``momentum=0.9`` for SGD.

    Returns
    -------
    (keras.Model, str, keras.optimizers.Optimizer)
        The compiled model, the loss name and the optimizer instance.
    """
    if not hasattr(keras.optimizers, optimizer_name):
        raise ValueError(f"Unknown optimizer '{optimizer_name}'. "
                         f"Use a class name from keras.optimizers (e.g. 'SGD', 'Adam').")

    if build_fn is None:
        build_fn = build_baseline_cnn
    elif not callable(build_fn):
        raise TypeError("build_fn must be a zero-argument callable that returns a keras.Model.")
    model = build_fn()
    if not isinstance(model, keras.Model):
        raise TypeError(f"build_fn() must return a keras.Model, got {type(model).__name__}.")
    lossfun = LOSS

    optimizer_class = getattr(keras.optimizers, optimizer_name)
    optimizer = optimizer_class(learning_rate=learning_rate, **optimizer_kwargs)

    # In Keras, loss, optimizer and metrics are attached to the model with compile()
    model.compile(optimizer=optimizer, loss=lossfun, metrics=["accuracy"])
    return model, lossfun, optimizer


if __name__ == "__main__":
    Create_Model("Adam")[0].summary()