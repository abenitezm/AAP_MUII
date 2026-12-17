"""Predicción sobre un audio nuevo (demo).

Uso:
    uv run python -m src.predict --audio /ruta/ave.mp3 --run runs/cnn
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import keras
import librosa
import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .audio import decode_to_wav, logmel  # noqa: E402
from .config import (  # noqa: E402
    CLIP_SECONDS,
    COMMON_NAMES,
    RESULTS_DIR,
    RUNS_DIR,
    SAMPLE_RATE,
    SPECIES_FAMILY,
    SPECIES_NAMES,
)

HOP_SECONDS = CLIP_SECONDS / 2  # 50 % de solapamiento entre ventanas


def analyze(path: Path, model: keras.Model, max_seconds: float):
    """Calcula la probabilidad media de todas las ventanas del audio."""
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        decode_to_wav(path, wav_path)

        window = int(CLIP_SECONDS * SAMPLE_RATE)
        hop = int(HOP_SECONDS * SAMPLE_RATE)
        with sf.SoundFile(wav_path) as f:
            total = min(len(f), int(max_seconds * SAMPLE_RATE))
            starts = list(range(0, max(1, total - window + 1), hop)) or [0]
            mels = []
            for start in starts:
                f.seek(start)
                signal = f.read(window, dtype="float32", always_2d=True)[:, 0]
                if len(signal) < window:
                    signal = np.pad(signal, (0, window - len(signal)))
                mels.append(logmel(signal))

    batch = np.stack(mels)[..., None]
    probabilities = model.predict(batch, verbose=0)
    return probabilities.mean(axis=0), mels, len(starts)


def show(path: Path, probabilities: np.ndarray, mel: np.ndarray, n_windows: int) -> None:
    order = np.argsort(probabilities)[::-1][:5]

    print(f"\nAudio: {path.name}  ({n_windows} ventanas de {CLIP_SECONDS:.0f} s)")
    print("-" * 58)
    for rank, index in enumerate(order, 1):
        print(
            f"{rank}. {SPECIES_NAMES[index]:28s} "
            f"{COMMON_NAMES[SPECIES_NAMES[index]]:22s} "
            f"{probabilities[index] * 100:5.1f} %"
        )
    print("-" * 58)
    print(f"Familia más probable: {SPECIES_FAMILY[SPECIES_NAMES[order[0]]]}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / f"prediccion_{path.stem[:40]}.png"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    librosa.display.specshow(
        mel, sr=SAMPLE_RATE, hop_length=512, x_axis="time", y_axis="mel", ax=axes[0],
    )
    axes[0].set_title("Espectrograma de la ventana de mayor energía")

    axes[1].barh(
        [COMMON_NAMES[SPECIES_NAMES[i]] for i in order[::-1]],
        probabilities[order[::-1]] * 100,
        color="#3b7dd8",
    )
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("Probabilidad (%)")
    axes[1].set_title("Top-5 especies")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Figura guardada en {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Predice la especie de un audio")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--run", default=str(RUNS_DIR / "cnn"))
    parser.add_argument("--max-seconds", type=float, default=60.0,
                        help="segundos a analizar (0 = todo el fichero)")
    parser.add_argument("--play", action="store_true", help="reproducir el audio")
    args = parser.parse_args()

    run_dir = Path(args.run)
    model = keras.models.load_model(run_dir / "modelo.keras")
    max_seconds = args.max_seconds if args.max_seconds > 0 else 1e9
    probabilities, mels, n_windows = analyze(Path(args.audio), model, max_seconds)

    # Se muestra la ventana con más energía (la última calculada no siempre lo es).
    energies = [float(np.mean(mel)) for mel in mels]
    best = int(np.argmax(energies))
    show(Path(args.audio), probabilities, mels[best], n_windows)

    if args.play:
        subprocess.run(["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", args.audio])


if __name__ == "__main__":
    main()
