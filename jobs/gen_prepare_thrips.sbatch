#!/usr/bin/env bash
#SBATCH --job-name=lld-genprepthr
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:15:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=FAIL
# Recortes de hoja + captions de Thrips para su LoRA.
source jobs/common_prelude.sh
time "$PY" src/gen/prepare_gen_dataset.py --name lld_thrips --classes Thrips --size 1024
echo "[$(date -Is)] ok gen_prepare_thrips"
