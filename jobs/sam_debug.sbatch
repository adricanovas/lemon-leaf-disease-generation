#!/usr/bin/env bash
#SBATCH --job-name=lld-samdbg
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=FAIL
source jobs/common_prelude.sh
"$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
time "$PY" src/audit/diagnose_sam_choice.py --n 4
