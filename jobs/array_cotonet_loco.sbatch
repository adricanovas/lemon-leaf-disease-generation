#!/usr/bin/env bash
#SBATCH --job-name=lld-loco
#SBATCH --partition=gpuMin
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:15:00
#SBATCH --array=0-24
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x_%A_%a.out
# Barrido LOCO de Cotonet en paralelo: 25 tareas = 5 armas x 5 folds.
# Cada tarea entrena ResNet18 en la L4 (torch/CUDA, no es un job de auditoría CPU) y
# escribe su propio CSV; el agregado se hace después con src/gen/summarise_synth.py.
source jobs/common_prelude.sh
exec 2>&1
"$PY" -c "import torch; print('GPU', torch.cuda.get_device_name(0))"
MON=logs/gpu-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv
bash jobs/gpu_monitor.sh "$MON" &
MONPID=$!
trap 'kill $MONPID 2>/dev/null || true' EXIT
bash jobs/run_task.sh cotonet_loco "$SLURM_ARRAY_TASK_ID"
kill $MONPID 2>/dev/null || true
"$PY" src/gen/gpu_report.py "$MON" > "logs/gpu-report-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt" 2>&1 || true
echo "[$(date -Is)] ok lld-loco $SLURM_ARRAY_TASK_ID"
