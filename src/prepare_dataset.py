"""Genera las features del dataset: espectrogramas mel + splits.

Salida en `data/`:
    X.npy        float16, (n_clips, 128, 188)
    y.npy        int16,   (n_clips,)  índice de especie
    clips.csv    metadatos de cada clip (fichero, especie, split, inicio...)

El split se hace POR GRABACIÓN (no por clip) para evitar fuga de datos:
todas las ventanas de una misma grabación caen en el mismo conjunto.
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from .audio import extract_crops, logmel
from .config import (
    DATA_DIR,
    METADATA_CSV,
    MP3_DIR,
    SEED,
    SPECIES_FAMILY,
    SPECIES_NAMES,
    TRAIN_RATIO,
    VAL_RATIO,
)


def _process_recording(task):
    """Extrae las ventanas de una grabación (se ejecuta en un proceso hijo)."""
    filename, label, species, split = task
    try:
        crops = extract_crops(MP3_DIR / filename)
    except Exception as error:  # fichero corrupto o ilegible
        return ("error", filename, str(error))

    rows = []
    for index, (start, signal) in enumerate(crops):
        rows.append(
            {
                "file": filename,
                "species": species,
                "family": SPECIES_FAMILY[species],
                "label": label,
                "split": split,
                "crop": index,
                "start_s": round(start, 2),
                "mel": logmel(signal),
            }
        )
    return ("ok", rows)


def assign_splits(recordings: pd.DataFrame, seed: int = SEED) -> dict[str, str]:
    """Reparte las grabaciones de cada especie en train/val/test."""
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}

    for species in SPECIES_NAMES:
        files = sorted(recordings.loc[recordings["species"] == species, "file"])
        rng.shuffle(files)
        n = len(files)
        n_train = int(round(TRAIN_RATIO * n))
        n_val = int(round(VAL_RATIO * n))
        for i, filename in enumerate(files):
            if i < n_train:
                assignment[filename] = "train"
            elif i < n_train + n_val:
                assignment[filename] = "val"
            else:
                assignment[filename] = "test"
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocesa el dataset de aves")
    parser.add_argument("--workers", type=int, default=8, help="procesos en paralelo")
    parser.add_argument("--limit", type=int, default=0, help="solo N grabaciones (pruebas)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Metadatos de las 20 especies elegidas.
    metadata = pd.read_csv(METADATA_CSV)
    metadata["species"] = (
        metadata["Genus"].str.strip() + " " + metadata["Specific_epithet"].str.strip()
    )
    metadata = metadata[metadata["species"].isin(SPECIES_NAMES)].copy()
    metadata["file"] = metadata["Path"].apply(lambda p: Path(str(p)).name)
    metadata = metadata[metadata["file"].apply(lambda f: (MP3_DIR / f).exists())]

    if args.limit:
        metadata = metadata.groupby("species").head(args.limit)

    recordings = metadata[["file", "species"]].drop_duplicates().reset_index(drop=True)
    recordings["label"] = recordings["species"].map({s: i for i, s in enumerate(SPECIES_NAMES)})
    splits = assign_splits(recordings)
    recordings["split"] = recordings["file"].map(splits)

    print(f"Grabaciones: {len(recordings)}")
    print(recordings.groupby("split").size().to_string())

    # 2. Extracción en paralelo.
    tasks = [
        (row.file, int(row.label), row.species, row.split)
        for row in recordings.itertuples()
    ]
    start = time.time()
    rows, errors = [], []
    context = get_context("spawn")
    with context.Pool(processes=args.workers, maxtasksperchild=40) as pool:
        for i, result in enumerate(pool.imap_unordered(_process_recording, tasks), 1):
            if result[0] == "error":
                errors.append((result[1], result[2]))
            else:
                rows.extend(result[1])
            if i % 50 == 0 or i == len(tasks):
                elapsed = time.time() - start
                print(f"  {i}/{len(tasks)} grabaciones ({elapsed:.0f} s)")

    if errors:
        print(f"Aviso: {len(errors)} grabaciones no se pudieron leer")
        for filename, error in errors[:5]:
            print(f"  {filename}: {error}")

    # 3. Guardado ordenado y reproducible.
    rows.sort(key=lambda r: (r["label"], r["file"], r["crop"]))
    X = np.stack([row.pop("mel") for row in rows]).astype(np.float16)
    table = pd.DataFrame(rows)
    y = table["label"].to_numpy(dtype=np.int16)

    np.save(DATA_DIR / "X.npy", X)
    np.save(DATA_DIR / "y.npy", y)
    table.to_csv(DATA_DIR / "clips.csv", index=False)

    print(f"\nClips: {len(table)}  |  forma X: {X.shape}  |  tamaño: {X.nbytes / 1e6:.0f} MB")
    print(table.groupby("split").size().to_string())
    print(f"Guardado en {DATA_DIR}")


if __name__ == "__main__":
    main()
