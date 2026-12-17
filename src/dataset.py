"""Carga de las features y construcción de los pipelines tf.data."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import BATCH_SIZE, DATA_DIR, N_CLASSES, SEED


@lru_cache(maxsize=1)
def load_arrays():
    """Carga X (float16), y (int16) y la tabla de clips (una sola vez)."""
    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")
    clips = pd.read_csv(DATA_DIR / "clips.csv")
    return X, y, clips


def make_datasets(batch_size: int = BATCH_SIZE, seed: int = SEED):
    """Devuelve (train, val, test, tabla_test).

    Las etiquetas se devuelven en one-hot porque la pérdida es categorical
    y así la métrica F1Score de Keras funciona sin ambigüedad.
    """
    X, y, clips = load_arrays()

    def build(split: str, training: bool) -> tf.data.Dataset:
        mask = (clips["split"] == split).to_numpy()
        xs, ys = X[mask], y[mask]

        dataset = tf.data.Dataset.from_tensor_slices((xs, ys))

        def prepare(x, label):
            x = tf.cast(x, tf.float32)
            x = tf.expand_dims(x, axis=-1)
            return x, tf.one_hot(tf.cast(label, tf.int32), N_CLASSES)

        dataset = dataset.map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            dataset = dataset.shuffle(len(xs), seed=seed, reshuffle_each_iteration=True)
        return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train = build("train", training=True)
    val = build("val", training=False)
    test = build("test", training=False)
    test_clips = clips.loc[clips["split"] == "test"].reset_index(drop=True)
    return train, val, test, test_clips
