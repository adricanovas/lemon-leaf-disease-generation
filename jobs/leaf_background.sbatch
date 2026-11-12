#!/usr/bin/env bash
#SBATCH --job-name=lld-leafbg
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:15:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# C1-e: hoja-sola vs fondo-solo (proxy Molhi 2611.00049) con mascara de color.
# Medido en el login: 0,124 s/imagen -> ~3,8 min para las 1.863 + 15 LinearSVC (1568 dim).
# --time = 3x lo medido.
source jobs/common_prelude.sh
time "$PY" src/audit/leaf_background_probe.py --long 192
echo "[$(date -Is)] ok leaf_background"
