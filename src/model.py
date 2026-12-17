"""Modelos: MLP de referencia y CNN para espectrogramas."""

from __future__ import annotations

import keras
from keras import layers

from .config import N_CLASSES, N_FRAMES, N_MELS


def build_mlp(dropout: float = 0.3) -> keras.Model:
    """Baseline sin sesgo inductivo: espectrograma aplanado + capas densas."""
    inputs = keras.Input(shape=(N_MELS, N_FRAMES, 1), name="mel")
    x = layers.Flatten()(inputs)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax", name="especie")(x)
    return keras.Model(inputs, outputs, name="mlp")


def build_cnn(dropout: float = 0.3) -> keras.Model:
    """CNN tipo LeNet-5 ampliada: 4 bloques conv-BN-ReLU-pool + GAP."""
    inputs = keras.Input(shape=(N_MELS, N_FRAMES, 1), name="mel")
    x = inputs
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax", name="especie")(x)
    return keras.Model(inputs, outputs, name="cnn")


BUILDERS = {
    "mlp": build_mlp,
    "cnn": build_cnn,
}


def build_model(name: str, dropout: float = 0.3) -> keras.Model:
    if name not in BUILDERS:
        raise ValueError(f"Modelo desconocido: {name}. Opciones: {list(BUILDERS)}")
    return BUILDERS[name](dropout=dropout)
