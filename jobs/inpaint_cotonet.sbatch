#!/usr/bin/env bash
#SBATCH --job-name=lld-inpaint
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Sintético con fondo real + hoja generada (inpainting SDXL 1.0 + LoRA de Cotonet).
source jobs/common_prelude.sh
exec 2>&1
"$PY" -c "import torch, diffusers; print('diffusers', diffusers.__version__, '|', torch.cuda.get_device_name(0))"
time "$PY" src/gen/make_inpaint.py --n 448 --out gen/samples/inpaint_cotonet/png \
    --lora gen/lora/cotonet/final --target Cotonet --exclude-campaign C5 --steps 30
echo "[$(date -Is)] ok inpaint_cotonet"
