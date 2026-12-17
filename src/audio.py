"""Audio: decodificación, selección de ventanas y espectrogramas log-mel.

Se usa ffmpeg para decodificar cualquier formato a WAV mono 32 kHz y
soundfile para leerlo por bloques. Así el consumo de memoria es constante
aunque una grabación dure 30 minutos.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .config import (
    CLIP_SECONDS,
    CROPS_PER_RECORDING,
    FMAX,
    FMIN,
    HOP_LENGTH,
    N_FFT,
    N_FRAMES,
    N_MELS,
    SAMPLE_RATE,
)


# ------------------------------------------------------------------ audio --
def decode_to_wav(path: Path, wav_path: Path) -> None:
    """Convierte un audio cualquiera a WAV mono 32 kHz con ffmpeg."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(path),
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", str(wav_path),
        ],
        check=True,
    )


def rms_envelope(wav_path: Path) -> np.ndarray:
    """Energía RMS por bloques de 1 segundo (lectura por bloques)."""
    values = []
    with sf.SoundFile(wav_path) as f:
        while True:
            block = f.read(SAMPLE_RATE, dtype="float32", always_2d=True)
            if len(block) == 0:
                break
            values.append(float(np.sqrt(np.mean(block[:, 0] ** 2))))
    return np.asarray(values, dtype=np.float32)


def pick_starts(envelope: np.ndarray, n_crops: int, clip_blocks: int) -> list[int]:
    """Elige las `n_crops` ventanas con más energía, sin solaparse.

    La puntuación de cada ventana es la media de la energía de sus bloques.
    """
    if envelope.size == 0:
        return [0]
    if envelope.size <= clip_blocks:
        return [0]

    kernel = np.ones(clip_blocks, dtype=np.float32) / clip_blocks
    scores = np.convolve(envelope, kernel, mode="valid")

    starts: list[int] = []
    blocked = np.zeros(scores.size, dtype=bool)
    for start in np.argsort(scores)[::-1]:
        if blocked[max(0, start - clip_blocks + 1): start + clip_blocks].any():
            continue
        starts.append(int(start))
        blocked[max(0, start - clip_blocks + 1): start + clip_blocks] = True
        if len(starts) == n_crops:
            break
    return starts


def extract_crops(path: Path, n_crops: int = CROPS_PER_RECORDING):
    """Devuelve [(segundo_inicio, señal de CLIP_SECONDS), ...]."""
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        decode_to_wav(path, wav_path)

        envelope = rms_envelope(wav_path)
        clip_blocks = max(1, int(round(CLIP_SECONDS)))
        starts = pick_starts(envelope, n_crops, clip_blocks)

        window = int(CLIP_SECONDS * SAMPLE_RATE)
        crops = []
        with sf.SoundFile(wav_path) as f:
            for start in starts:
                f.seek(int(start * SAMPLE_RATE))
                signal = f.read(window, dtype="float32", always_2d=True)[:, 0]
                if len(signal) < window:
                    signal = np.pad(signal, (0, window - len(signal)))
                crops.append((float(start), signal))
    return crops


# --------------------------------------------------------- espectrograma --
def logmel(signal: np.ndarray) -> np.ndarray:
    """Espectrograma log-mel normalizado en [0, 1] con forma (N_MELS, N_FRAMES)."""
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)  # rango [-80, 0] dB

    # Ajuste exacto al número de frames esperado (por si cambia la versión).
    if mel_db.shape[1] < N_FRAMES:
        mel_db = np.pad(mel_db, ((0, 0), (0, N_FRAMES - mel_db.shape[1])))
    mel_db = mel_db[:, :N_FRAMES]

    # Normalización min-max por clip: robusta frente a grabaciones con
    # distinto nivel de ruido y compatible con modelos preentrenados.
    minimum = float(mel_db.min())
    maximum = float(mel_db.max())
    normalized = (mel_db - minimum) / (maximum - minimum + 1e-6)
    return normalized.astype(np.float32)
