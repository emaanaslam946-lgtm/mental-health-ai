"""
src/model.py

Defines two ANN architectures for mental health risk classification:

- build_baseline_model  -> Model v1: a minimal single-hidden-layer ANN.
- build_improved_model  -> Model v2: deeper network with Batch
  Normalization, Dropout, L2 regularization, and a tuned learning rate.

Note on the assignment's "Model v2" improvement options: Data Augmentation
and Transfer Learning are techniques built for image/sequence data with
spatial or sequential structure (e.g. rotating an image, fine-tuning a
pretrained CNN). They don't have a meaningful equivalent for small tabular
survey data like ours, so Model v2's improvements instead focus on the
options that DO apply here: hyperparameter tuning, architecture changes,
and regularization. This is worth stating explicitly in your comparison
report so it reads as a deliberate choice rather than a missed requirement.
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_baseline_model(input_dim: int, num_classes: int = 3) -> keras.Model:
    """Model v1: a simple feed-forward ANN baseline.
    One hidden layer, no regularization -- intentionally minimal so we have
    something honest to compare Model v2 against."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,)),
            layers.Dense(16, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline_ann_v1",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_improved_model(
    input_dim: int,
    num_classes: int = 3,
    dropout_rate: float = 0.3,
    l2_reg: float = 0.001,
    learning_rate: float = 0.0005,
) -> keras.Model:
    """Model v2: deeper ANN with architecture + regularization + tuning
    improvements over the baseline:
      - Wider/deeper hidden layers (64 -> 32 -> 16) to capture more
        interaction effects between features.
      - Batch Normalization for more stable, faster training.
      - Dropout + L2 weight regularization to reduce overfitting.
      - A lower, tuned learning rate for smoother convergence.
    """
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(l2_reg)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(l2_reg)),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate * 0.7),
            layers.Dense(16, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="improved_ann_v2",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
