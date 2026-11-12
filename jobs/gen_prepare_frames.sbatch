#!/usr/bin/env bash
#SBATCH --job-name=lld-genframes
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Dataset de ENCUADRE COMPLETO para el generador: centro cuadrado 1024, nota tapada
# en blanco. Es el que permite sintetizar escenas, no recortes, para que el test
# real vs sintético no mida un salto de encuadre.
source jobs/common_prelude.sh
time "$PY" src/gen/prepare_gen_dataset.py --name lld_frames --mode frame --size 1024
time "$PY" src/gen/prepare_gen_dataset.py --name lld_frames_cotonet --classes Cotonet --mode frame --size 1024
echo "[$(date -Is)] ok gen_prepare_frames"
