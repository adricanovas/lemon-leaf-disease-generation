#!/usr/bin/env bash
# Regenera TODAS las figuras del paper desde los datos (ninguna se edita a mano).
#   PDF -> ../Conference-Lemon-imagen-generation/figures/   (lo que incluye LaTeX)
#   PNG -> results/figures/                                  (control visual)
# Requisitos: .venv con numpy, pandas, matplotlib, pillow, scipy
#   uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements-figures.txt
# Datos: Lemon/ (dataset), masks/leaf/ (SAM 2) y gen/samples/*/png (unas pocas muestras por
# arma bastan), todo desde el clúster con ./srsync.sh pull / rsync.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
"$PY" src/figures/fig_examples.py
"$PY" src/figures/fig_dose_tail.py
