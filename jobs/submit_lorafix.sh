#!/usr/bin/env bash
# Cadena de la corrección del LoRA (2026-11-11):
#   humo con/sin LoRA (sale 1 si no cambia nada) -> re-muestreo de 4 armas -> evaluación (7 tareas)
# Uso: ./srsync.sh remote 'bash jobs/submit_lorafix.sh'
# Al terminar: ./srsync.sh pull && .venv/bin/python src/gen/summarise_synth.py && \
#              .venv/bin/python src/gen/eval_sweep.py && bash scripts/make_figures.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CHK=$(sbatch --parsable jobs/lora_check.sbatch);                               echo "humo:       $CHK"
SMP=$(sbatch --parsable --dependency=afterok:"$CHK" jobs/resample_v2.sbatch);   echo "muestreo:   $SMP"
EVA=$(sbatch --parsable --dependency=afterok:"$SMP" jobs/array_cotonet_v2.sbatch); echo "evaluación: $EVA"
squeue -u "$USER" -o "%.12i %.14j %.8T %.10M %R"
