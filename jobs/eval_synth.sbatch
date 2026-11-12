#!/usr/bin/env bash
#SBATCH --job-name=lld-evalsyn
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Evaluación real+sintético vs real, en LOCO y en 5-fold aleatorio.
# Se pasa todo por argumentos para poder reutilizar el sbatch con otra clase.
source jobs/common_prelude.sh
exec 2>&1   # el traceback de python al mismo .out
"$PY" -c "import torch; print('GPU', torch.cuda.get_device_name(0))"
time "$PY" src/gen/eval_synthetic.py "$@"
echo "[$(date -Is)] ok eval_synth"
