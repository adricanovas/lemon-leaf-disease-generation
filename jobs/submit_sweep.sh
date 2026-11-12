#!/usr/bin/env bash
# Lanza el barrido completo de síntesis repartido entre las dos particiones de GPU baratas.
# `gpu` (L40S) y `gpuMin` (L4) tienen el MISMO peso de facturación por GPU (GRES/gpu=10.0,
# verificado con `scontrol show partition`), y la L40S es ~2-3x más rápida: se manda allí
# todo lo que quepa y el resto a las L4. gpuUltra (H100, GRES/gpu=25) no se toca.
#
#   52 tareas en total:
#     lld-loco  25 = 5 armas x 5 folds (LOCO Cotonet; dosis completa sólo en C5)
#     lld-rand   3 = 5-fold aleatorio de las 3 armas que aportan
#     lld-cola  24 = (LeafMiner 5 + Aphid 3 folds) x 3 armas
set -euo pipefail
cd "$(dirname "$0")/.."

# OJO: el #SBATCH de los arrays pide gres=gpu:nvidia_l4:1 y en la partición gpu ese GRES no
# existe (allí es nvidia_l40s). Se sobrescribe con --gres=gpu:1 en la línea de envío.
p() { sbatch --parsable --gres=gpu:1 "$@" | tail -1; }

echo "== lld-loco (25 tareas)"
echo "   L40S  0-12 : $(p --job-name=lld-loco-l40s --partition=gpu    --array=0-12  jobs/array_cotonet_loco.sbatch)"
echo "   L4   13-24 : $(p --job-name=lld-loco-l4    --partition=gpuMin --array=13-24 jobs/array_cotonet_loco.sbatch)"

echo "== lld-rand (3 tareas, L40S)"
echo "   L40S   0-2 : $(p --job-name=lld-rand --partition=gpu --array=0-2 jobs/array_cotonet_random5.sbatch)"

echo "== lld-cola (24 tareas)"
echo "   L40S  0-11 : $(p --job-name=lld-cola-l40s --partition=gpu    --array=0-11  jobs/array_cola_loco.sbatch)"
echo "   L4   12-23 : $(p --job-name=lld-cola-l4    --partition=gpuMin --array=12-23 jobs/array_cola_loco.sbatch)"

echo
squeue -u "$USER" -o "%.10i %.14j %.10P %.8T %.8M %R" | head -20
echo "tareas en cola: $(squeue -u "$USER" -h | wc -l)"
