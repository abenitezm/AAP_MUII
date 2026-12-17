"""Configuración central del proyecto.

Todo lo que se puede cambiar (rutas, especies, parámetros de audio y de
entrenamiento) está aquí, para que el resto de scripts sean fáciles de leer.
"""

from pathlib import Path

# ---------------------------------------------------------------- rutas ----
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = ROOT / "archive"
MP3_DIR = ARCHIVE_DIR / "mp3"
METADATA_CSV = ARCHIVE_DIR / "metadata.csv"

DATA_DIR = ROOT / "data"        # features y splits generados
RUNS_DIR = ROOT / "runs"        # un directorio por experimento
RESULTS_DIR = ROOT / "results"  # figuras globales (EDA, comparativa, demo)

# ------------------------------------------------------------- especies ----
# Solo especies presentes en Extremadura (nidificantes, invernantes o
# migrantes de paso). Se excluyen las rarezas y la clase "Sonus naturalis"
# (paisajes sonoros con varias especies a la vez).
# (nombre científico, nombre común, familia)
SPECIES = [
    ("Sylvia atricapilla", "Curruca capirotada", "Sylviidae"),
    ("Sylvia borin", "Curruca mosquitera", "Sylviidae"),
    ("Sylvia communis", "Curruca zarcera", "Sylviidae"),
    ("Phylloscopus collybita", "Mosquitero común", "Phylloscopidae"),
    ("Phylloscopus trochilus", "Mosquitero musical", "Phylloscopidae"),
    ("Phylloscopus sibilatrix", "Mosquitero silbador", "Phylloscopidae"),
    ("Acrocephalus arundinaceus", "Carricero tordal", "Acrocephalidae"),
    ("Acrocephalus schoenobaenus", "Carricero común", "Acrocephalidae"),
    ("Turdus merula", "Mirlo común", "Turdidae"),
    ("Turdus philomelos", "Zorzal común", "Turdidae"),
    ("Emberiza calandra", "Triguero", "Emberizidae"),
    ("Emberiza cirlus", "Escribano soteño", "Emberizidae"),
    ("Emberiza hortulana", "Escribano hortelano", "Emberizidae"),
    ("Fringilla coelebs", "Pinzón vulgar", "Fringillidae"),
    ("Chloris chloris", "Verderón común", "Fringillidae"),
    ("Carduelis carduelis", "Jilguero europeo", "Fringillidae"),
    ("Linaria cannabina", "Pardillo común", "Fringillidae"),
    ("Erithacus rubecula", "Petirrojo europeo", "Muscicapidae"),
    ("Luscinia megarhynchos", "Ruiseñor común", "Muscicapidae"),
    ("Luscinia svecica", "Pechiazul", "Muscicapidae"),
]

SPECIES_NAMES = [s[0] for s in SPECIES]
COMMON_NAMES = {s[0]: s[1] for s in SPECIES}
SPECIES_FAMILY = {s[0]: s[2] for s in SPECIES}
FAMILIES = list(dict.fromkeys(s[2] for s in SPECIES))
N_CLASSES = len(SPECIES)

# --------------------------------------------------------------- audio ----
SAMPLE_RATE = 32_000      # Hz (BirdNET y la mayoría de modelos bioacústicos)
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
FMIN = 50
FMAX = SAMPLE_RATE // 2

CLIP_SECONDS = 3.0        # duración de cada ventana de análisis
CROPS_PER_RECORDING = 3   # ventanas de mayor energía que se guardan por audio
N_FRAMES = 1 + int(CLIP_SECONDS * SAMPLE_RATE) // HOP_LENGTH  # 188

# ---------------------------------------------------------------- split ---
SEED = 1
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# el resto (0.15) es test

# -------------------------------------------------------- entrenamiento ---
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
LABEL_SMOOTHING = 0.05
