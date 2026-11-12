#!/usr/bin/env bash
#SBATCH --job-name=lld-leafbgsam
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# C1-e v2: mismo protocolo hoja/fondo pero con las máscaras SAM (deja de ser cota inferior).
# Depende de que exista masks/leaf/ (job lld-sammask).
source jobs/common_prelude.sh
test -d masks/leaf || { echo "ERROR: falta masks/leaf"; exit 3; }
echo "máscaras: $(ls masks/leaf | wc -l)"
time "$PY" src/audit/leaf_background_probe.py --long 192 --masks masks/leaf --tag _sam
echo "[$(date -Is)] ok leaf_bg_sam"
