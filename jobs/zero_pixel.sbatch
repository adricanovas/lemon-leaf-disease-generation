#!/usr/bin/env bash
#SBATCH --job-name=lld-zeropx
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:15:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# C1-c: clasificador sin píxeles de hoja (metadatos / estadísticas / ambos).
# No decodifica imagenes: solo metadata.csv y jpeg_quality.csv.
# Medido en el login (150 iteraciones): 7,9 s el ajuste C y 5,3 s el B -> 45 ajustes ~4,6 min.
# --time = 3x lo medido.
source jobs/common_prelude.sh
time "$PY" src/audit/zero_pixel_probe.py
echo "[$(date -Is)] ok zero_pixel"
