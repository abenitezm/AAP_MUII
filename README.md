# Clasificación de aves de Extremadura por audio

> Samuel Mena Fernández y Adrián Benítez Merino,
> Aprendizaje Automático y Aprendizaje Profundo (AAP)

A partir de grabaciones de Xeno-canto se identifica la especie de ave (20
especies presentes en Extremadura) usando espectrogramas log-mel de 3 
segundos. Se comparan dos modelos en Keras/TensorFlow: un MLP de referencia
y una CNN de la familia LeNet-5. El dataset original está en `archive/` 
(`metadata.csv` y `mp3/`).

## Requisitos y entorno

- [`uv`](https://docs.astral.sh/uv/) y `ffmpeg` instalados en el sistema.
- Python 3.11 (lo fija `.python-version`).
- No hace falta GPU.

```bash
sudo apt install ffmpeg   # si no lo tienes
uv sync                   # crea .venv e instala las dependencias
```

## Cómo se ejecuta

```bash
# 1. Análisis exploratorio del dataset
uv run python -m src.eda

# 2. Preprocesado: genera data/
uv run python -m src.prepare_dataset --workers 8

# 3. Entrenamiento
uv run python -m src.train --model mlp
uv run python -m src.train --model cnn

# 4. Evaluación sobre test
uv run python -m src.evaluate --run runs/mlp
uv run python -m src.evaluate --run runs/cnn
uv run python -m src.evaluate --compare

# 5. Demo con un audio nuevo
uv run python -m src.predict --audio archive/mp3/ARCHIVO.mp3 --run runs/cnn --play
```

El entrenamiento y la evaluación completos también se lanzan de una vez con:

```bash
bash scripts/run_experiments.sh
```

## Datos

Las grabaciones no se incluyen en el repositorio: sí se incluye
`archive/metadata.csv` con el listado exacto de ficheros. Para reproducir el
proyecto, coloca los mp3 en `archive/mp3/` manteniendo los nombres del CSV.
[Birdsongs from Europe (Kaggle)](https://www.kaggle.com/datasets/monogenea/birdsongs-from-europe)

## Para qué sirve cada archivo

| Archivo | Función |
|---|---|
| `pyproject.toml` | dependencias y configuración del entorno `uv` |
| `.python-version` | versión de Python (3.11) |
| `scripts/run_experiments.sh` | entrena MLP y CNN, evalúa y genera la comparativa |
| `src/config.py` | especies, rutas, semilla y parámetros de audio y entrenamiento |
| `src/audio.py` | decodificación a 32 kHz, selección de ventanas y espectrograma log-mel |
| `src/prepare_dataset.py` | extrae las features, asigna los splits y guarda `data/` |
| `src/dataset.py` | carga los arrays y construye los pipelines `tf.data` |
| `src/model.py` | arquitecturas MLP y CNN |
| `src/train.py` | entrenamiento, callbacks y guardado del experimento |
| `src/evaluate.py` | métricas, matrices de confusión, curvas y comparativa |
| `src/predict.py` | demo: predice la especie de un audio nuevo |
| `src/eda.py` | estadísticas y figuras exploratorias del dataset |
| `archive/` | dataset original (`metadata.csv` y `mp3/`) |
| `data/` | generado: `X.npy`, `y.npy` y `clips.csv` |
| `runs/` | generado: un directorio por experimento |
| `results/` | generado: figuras globales y comparativa |
