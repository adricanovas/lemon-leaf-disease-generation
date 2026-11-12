#!/usr/bin/env bash
#SBATCH --job-name=lld-ctrl-gen
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:30:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
# Control de montaje de clase equivocada: el MISMO collage que copypaste_cotonet (hojas de
# C5 sobre fondos de C1-C4, misma geometría y jitter, misma semilla) pero con hojas de
# Thrips. Si el clasificador reconoce el Cotonet real de C5 entrenado con esto, lo que
# aprende es el collage o la hoja de C5, no la lesión. Evaluación: jobs/array_controls.sbatch.
source jobs/common_prelude.sh
time "$PY" src/gen/make_copypaste.py --classes Thrips --leaf-campaign C5 --n 448 \
    --out gen/samples/copypaste_wrongclass_thrips_c5/png --exclude-campaign C5
echo "[$(date -Is)] ok ctrl-gen"
