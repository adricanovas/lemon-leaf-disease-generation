#!/usr/bin/env bash
#SBATCH --job-name=lld-copypaste
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Baseline no generativo: hojas de Cotonet pegadas sobre fondos de C1-C4.
source jobs/common_prelude.sh
time "$PY" src/gen/make_copypaste.py --classes Cotonet --n 448 \
    --out gen/samples/copypaste_cotonet/png --exclude-campaign C5
echo "[$(date -Is)] ok copypaste"
