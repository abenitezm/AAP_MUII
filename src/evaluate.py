"""Evaluación sobre test: métricas, matrices de confusión y curvas.

Uso:
    uv run python -m src.evaluate --run runs/cnn
    uv run python -m src.evaluate --compare        # tabla de todos los runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import (  # noqa: E402
    COMMON_NAMES,
    FAMILIES,
    N_CLASSES,
    RESULTS_DIR,
    RUNS_DIR,
    SPECIES_FAMILY,
    SPECIES_NAMES,
)
from .dataset import make_datasets  # noqa: E402

SHORT_NAMES = [f"{s.split()[0][0]}. {s.split()[1]}" for s in SPECIES_NAMES]


def top_k_accuracy(probabilities: np.ndarray, labels: np.ndarray, k: int = 3) -> float:
    best = np.argsort(probabilities, axis=1)[:, -k:]
    return float(np.mean([label in row for label, row in zip(labels, best)]))


def plot_confusion(matrix, labels, title, path, figsize=(9, 8), annotate=False):
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Especie real")
    ax.set_title(title)
    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if matrix[i, j] > 0.005:
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                            fontsize=8, color="black" if matrix[i, j] < 0.6 else "white")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["loss"], label="entrenamiento")
    axes[0].plot(history["val_loss"], label="validación")
    axes[0].set_title("Pérdida")
    axes[0].set_xlabel("época")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history["f1"], label="entrenamiento")
    axes[1].plot(history["val_f1"], label="validación")
    axes[1].set_title("F1 macro")
    axes[1].set_xlabel("época")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_run(run_dir: Path) -> dict:
    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    _, _, test, test_clips = make_datasets(batch_size=32)

    model = keras.models.load_model(run_dir / "modelo.keras")
    probabilities = model.predict(test, verbose=0)
    labels = test_clips["label"].to_numpy()

    # --- Métricas a nivel de clip -------------------------------------
    predictions = probabilities.argmax(axis=1)
    clip_metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro")),
        "top3_accuracy": top_k_accuracy(probabilities, labels, k=3),
    }

    # --- Métricas a nivel de grabación (media de sus ventanas) --------
    test_clips = test_clips.copy()
    for index, species in enumerate(SPECIES_NAMES):
        test_clips[f"p{index}"] = probabilities[:, index]
    prob_columns = [f"p{index}" for index in range(N_CLASSES)]

    grouped = test_clips.groupby("file")[prob_columns].mean()
    true_files = test_clips.groupby("file")["label"].first()
    file_predictions = grouped.to_numpy().argmax(axis=1)
    recording_metrics = {
        "accuracy": float(accuracy_score(true_files, file_predictions)),
        "f1_macro": float(f1_score(true_files, file_predictions, average="macro")),
        "top3_accuracy": top_k_accuracy(grouped.to_numpy(), true_files.to_numpy(), k=3),
    }

    # --- Informe por especie -----------------------------------------
    report = classification_report(
        labels, predictions, labels=range(N_CLASSES),
        target_names=SPECIES_NAMES, output_dict=True, zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(run_dir / "informe_por_especie.csv")

    # --- Figuras ------------------------------------------------------
    matrix = confusion_matrix(labels, predictions, labels=range(N_CLASSES))
    matrix_norm = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    plot_confusion(matrix_norm, SHORT_NAMES, "Matriz de confusión (test, por clip)",
                   run_dir / "matriz_confusion.png", figsize=(10, 9))

    family_index = {family: i for i, family in enumerate(FAMILIES)}
    true_families = [family_index[SPECIES_FAMILY[s]] for s in test_clips["species"]]
    pred_families = [family_index[SPECIES_FAMILY[SPECIES_NAMES[p]]] for p in predictions]
    family_matrix = confusion_matrix(true_families, pred_families, labels=range(len(FAMILIES)))
    family_matrix = family_matrix / np.maximum(family_matrix.sum(axis=1, keepdims=True), 1)
    plot_confusion(family_matrix, FAMILIES, "Matriz de confusión por familia",
                   run_dir / "matriz_familias.png", figsize=(7, 6), annotate=True)

    per_class = f1_score(labels, predictions, average=None, labels=range(N_CLASSES))
    order = np.argsort(per_class)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([SHORT_NAMES[i] for i in order], per_class[order], color="#3b7dd8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1")
    ax.set_title("F1 por especie (test)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / "f1_por_especie.png", dpi=150)
    plt.close(fig)

    history_path = run_dir / "historial.csv"
    if history_path.exists():
        plot_curves(pd.read_csv(history_path), run_dir / "curvas.png")

    # --- Errores más frecuentes --------------------------------------
    errors = []
    for true, pred, file in zip(labels, predictions, test_clips["file"]):
        if true != pred:
            errors.append((SPECIES_NAMES[true], SPECIES_NAMES[pred], file))
    with open(run_dir / "errores.txt", "w", encoding="utf-8") as f:
        for true, pred, file in errors:
            f.write(f"{true} -> {pred}  ({file})\n")

    metrics = {
        "run": run_dir.name,
        "modelo": config["modelo"],
        "epocas_entrenadas": len(pd.read_csv(history_path)) if history_path.exists() else 0,
        "mejor_val_f1": config.get("mejor_val_f1"),
        "clip": clip_metrics,
        "grabacion": recording_metrics,
        "n_clips_test": int(len(labels)),
        "n_grabaciones_test": int(len(true_files)),
    }
    with open(run_dir / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n=== {run_dir.name} ===")
    print(f"Clip:       acc={clip_metrics['accuracy']:.3f}  "
          f"F1={clip_metrics['f1_macro']:.3f}  top3={clip_metrics['top3_accuracy']:.3f}")
    print(f"Grabación:  acc={recording_metrics['accuracy']:.3f}  "
          f"F1={recording_metrics['f1_macro']:.3f}  top3={recording_metrics['top3_accuracy']:.3f}")
    print(f"Errores: {len(errors)} / {len(labels)} clips")
    return metrics


def compare_runs() -> None:
    files = sorted(RUNS_DIR.glob("*/metricas.json"))
    if not files:
        print("No hay métricas. Ejecuta primero src.evaluate sobre algún run.")
        return

    rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    table = pd.DataFrame(
        [
            {
                "run": row["run"],
                "modelo": row["modelo"],
                "epocas": row["epocas_entrenadas"],
                "val_f1": row["mejor_val_f1"],
                "test_f1_clip": row["clip"]["f1_macro"],
                "test_f1_grabacion": row["grabacion"]["f1_macro"],
                "test_acc_grabacion": row["grabacion"]["accuracy"],
            }
            for row in rows
        ]
    ).sort_values("test_f1_grabacion", ascending=False)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "comparativa.csv", index=False)
    print(table.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(table["run"], table["test_f1_grabacion"], color="#3b7dd8")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 macro (test, por grabación)")
    ax.set_title("Comparativa de modelos")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "comparativa.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa un experimento")
    parser.add_argument("--run", default=str(RUNS_DIR / "cnn"))
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    if args.compare:
        compare_runs()
    else:
        evaluate_run(Path(args.run))


if __name__ == "__main__":
    main()
