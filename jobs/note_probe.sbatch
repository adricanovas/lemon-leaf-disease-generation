#!/usr/bin/env bash
#SBATCH --job-name=lld-noteprobe
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:12:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# C1-d: detección de la nota manuscrita en las 1.863 imágenes + clasificador
# entrenado SOLO con el recorte de la nota (fuga de etiqueta medida).
# Recursos medidos en el login de slurm-ctrl con este interprete: 0,214 s/imagen
# (15 imagenes, 15/15 con nota) -> ~6,7 min para las 1.863; ~300 MB de RSS con los features.
# --time = 1,8x lo medido (margen sobre 6,7 min).
source jobs/common_prelude.sh
time "$PY" src/audit/note_probe.py
echo "[$(date -Is)] ok note_probe"
