#!/usr/bin/env bash
# Encola los controles del montaje: genera el collage de clase equivocada (CPU) y, cuando
# termina, el array de evaluación (3 tareas en gpuMin/L4). Uso, desde el repo sincronizado:
#   ./srsync.sh remote 'bash jobs/submit_controls.sh'
# Al terminar: ./srsync.sh pull && .venv/bin/python src/gen/control_analysis.py
set -euo pipefail
cd "$(dirname "$0")/.."
GEN=$(sbatch --parsable jobs/controls.sbatch)
echo "generación: $GEN"
EVAL=$(sbatch --parsable --dependency=afterok:"$GEN" jobs/array_controls.sbatch)
echo "evaluación: $EVAL (depende de $GEN)"
squeue -u "$USER" -o "%.10i %.14j %.8T %.10M %R"
