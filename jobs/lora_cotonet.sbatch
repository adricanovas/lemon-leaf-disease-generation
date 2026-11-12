#!/usr/bin/env bash
#SBATCH --job-name=lld-loracot
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# LoRA SDXL de Cotonet (225 imágenes, la clase con 1/12 de cobertura).
# 1000 pasos x batch 1 x accum 4 = 4000 micro-lotes (unas 18 vueltas al set).
# Medido en la prueba de humo: 0,95 s por micro-lote en H100 -> ~63 min + 4 de carga.
source jobs/common_prelude.sh
"$PY" -c "import torch, diffusers; print('diffusers', diffusers.__version__, '|', torch.cuda.get_device_name(0))"
time "$PY" src/gen/train_lora_sdxl.py --data-dir gen/data/lld_cotonet --output-dir gen/lora/cotonet \
    --steps 1000 --batch 1 --grad-accum 4 --rank 16 --lr 1e-4 --save-every 250 --resolution 1024
echo "[$(date -Is)] ok lora_cotonet"
