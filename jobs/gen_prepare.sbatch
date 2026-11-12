#!/usr/bin/env bash
#SBATCH --job-name=lld-genprep
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Prepara los recortes de hoja (1024 px, sin nota) y los captions con atributos
# para el generador. Salida en gen/data/{lld_all,lld_cotonet}.
source jobs/common_prelude.sh
time "$PY" src/gen/prepare_gen_dataset.py --name lld_all --size 1024
time "$PY" src/gen/prepare_gen_dataset.py --name lld_cotonet --classes Cotonet --size 1024
echo "[$(date -Is)] ok gen_prepare"
