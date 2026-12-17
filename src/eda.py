"""Análisis exploratorio del dataset.

Uso:
    uv run python -m src.eda
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .audio import extract_crops, logmel  # noqa: E402
from .config import (  # noqa: E402
    DATA_DIR,
    METADATA_CSV,
    MP3_DIR,
    RESULTS_DIR,
    SPECIES,
    SPECIES_NAMES,
)

SHORT_NAMES = [f"{s.split()[0][0]}. {s.split()[1]}" for s in SPECIES_NAMES]


def minutes(value: str) -> float:
    try:
        minutes_part, seconds_part = str(value).split(":")
        return int(minutes_part) + int(seconds_part) / 60
    except (ValueError, AttributeError):
        return np.nan


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(METADATA_CSV)
    data["species"] = (
        data["Genus"].str.strip() + " " + data["Specific_epithet"].str.strip()
    )
    data = data[data["species"].isin(SPECIES_NAMES)].copy()
    data["minutes"] = data["Length"].apply(minutes)
    data["file"] = data["Path"].apply(lambda p: Path(str(p)).name)

    print(f"Grabaciones: {len(data)}  |  especies: {data['species'].nunique()}")
    print(f"Duración total: {data['minutes'].sum() / 60:.1f} h")
    print(f"Duración mediana: {data['minutes'].median():.1f} min")
    print("\nPor especie:")
    summary = (
        data.groupby("species")
        .agg(n=("file", "size"), minutos=("minutes", "sum"), calidad_A=("Quality", lambda q: (q == "A").sum()))
        .reset_index()
    )
    summary["horas"] = summary["minutos"] / 60
    summary.to_csv(DATA_DIR / "resumen_dataset.csv", index=False)
    print(summary[["species", "n", "horas", "calidad_A"]].to_string(index=False))

    # --- Duración por especie -----------------------------------------
    order = data.groupby("species")["minutes"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.boxplot(
        [data.loc[data["species"] == s, "minutes"].dropna() for s in order],
        orientation="horizontal",
    )
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([SHORT_NAMES[SPECIES_NAMES.index(s)] for s in order])
    ax.set_xlabel("Duración de la grabación (min)")
    ax.set_title("Duración por especie")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_duraciones.png", dpi=150)
    plt.close(fig)

    # --- Calidad por especie ------------------------------------------
    quality = pd.crosstab(data["species"], data["Quality"])
    quality = quality.reindex(SPECIES_NAMES).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 7))
    left = np.zeros(len(quality))
    for column, color in zip(["A", "B", "no score"], ["#2e8b57", "#e0a800", "#999999"]):
        if column in quality:
            ax.barh(quality.index, quality[column], left=left, label=column, color=color)
            left += quality[column].to_numpy()
    ax.set_xlabel("Nº de grabaciones")
    ax.set_title("Calidad de las grabaciones (A = alta, B = media)")
    ax.legend(title="Quality")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_calidad.png", dpi=150)
    plt.close(fig)

    # --- Países --------------------------------------------------------
    countries = data["Country"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    countries.sort_values().plot.barh(ax=ax, color="#3b7dd8")
    ax.set_xlabel("Nº de grabaciones")
    ax.set_title("Procedencia de las grabaciones (top 10)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_paises.png", dpi=150)
    plt.close(fig)

    # --- Un espectrograma de ejemplo por especie ----------------------
    fig, axes = plt.subplots(4, 5, figsize=(15, 9))
    for ax, (scientific, common, _) in zip(axes.ravel(), SPECIES):
        row = data[data["species"] == scientific].iloc[0]
        try:
            _, signal = extract_crops(MP3_DIR / row["file"], n_crops=1)[0]
            ax.imshow(logmel(signal), aspect="auto", origin="lower", cmap="magma")
        except Exception:
            ax.text(0.5, 0.5, "no disponible", ha="center")
        ax.set_title(f"{common}\n({scientific})", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Espectrogramas log-mel de ejemplo (ventana de 3 s)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_espectrogramas.png", dpi=150)
    plt.close(fig)

    print(f"\nFiguras guardadas en {RESULTS_DIR}")


if __name__ == "__main__":
    main()
