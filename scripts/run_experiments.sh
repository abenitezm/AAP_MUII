#!/usr/bin/env bash
# Entrena los dos experimentos del proyecto (MLP y CNN) y genera la comparativa.
# Uso: bash scripts/run_experiments.sh
set -euo pipefail

cd "$(dirname "$0")/.."

uv run python -m src.train --model mlp --epochs 40
uv run python -m src.train --model cnn --epochs 40

for run in mlp cnn; do
    uv run python -m src.evaluate --run "runs/$run"
done

uv run python -m src.evaluate --compare
