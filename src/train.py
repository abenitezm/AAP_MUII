"""Entrenamiento de un modelo con callbacks, métricas y guardado de resultados."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .config import (
    BATCH_SIZE,
    DROPOUT,
    EPOCHS,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    N_CLASSES,
    RUNS_DIR,
    SEED,
    WEIGHT_DECAY,
)
from .dataset import load_arrays, make_datasets
from .model import build_model


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena un clasificador de aves")
    parser.add_argument("--model", choices=["mlp", "cnn"], default="cnn")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--name", default=None, help="nombre del experimento")
    parser.add_argument("--patience", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seeds()

    name = args.name or args.model
    run_dir = RUNS_DIR / name
    if run_dir.exists():
        name = f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)

    train, val, test, test_clips = make_datasets(batch_size=args.batch_size)

    model = build_model(args.model, dropout=args.dropout)

    steps_per_epoch = max(1, train.cardinality().numpy())
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=args.lr,
        decay_steps=steps_per_epoch * args.epochs,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=schedule, weight_decay=WEIGHT_DECAY),
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy", keras.metrics.F1Score(average="macro", name="f1")],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(run_dir / "modelo.keras"),
            monitor="val_f1", mode="max", save_best_only=True, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_f1", mode="max", patience=args.patience,
            restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.CSVLogger(str(run_dir / "historial.csv")),
    ]

    model.summary()
    history = model.fit(
        train,
        validation_data=val,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    # El modelo ya tiene restaurados los mejores pesos (EarlyStopping).
    model.save(run_dir / "modelo.keras")
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "nombre": name,
                "modelo": args.model,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "weight_decay": WEIGHT_DECAY,
                "dropout": args.dropout,
                "label_smoothing": LABEL_SMOOTHING,
                "semilla": SEED,
                "clases": N_CLASSES,
                "n_clips_train": int((load_arrays()[2]["split"] == "train").sum()),
                "keras": keras.__version__,
                "tensorflow": tf.__version__,
                "mejor_val_f1": max(history.history.get("val_f1", [float("nan")])),
            },
            f,
            indent=2,
        )

    print(f"\nExperimento guardado en {run_dir}")


if __name__ == "__main__":
    main()
