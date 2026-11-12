#!/usr/bin/env bash
#SBATCH --job-name=lld-notemask
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Condición "nota enmascarada": cuánto cae la accuracy al tapar la nota manuscrita.
source jobs/common_prelude.sh
time "$PY" src/audit/note_masked_probe.py
echo "[$(date -Is)] ok note_masked"
