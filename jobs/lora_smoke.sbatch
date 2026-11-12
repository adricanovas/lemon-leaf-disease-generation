#!/usr/bin/env bash
#SBATCH --job-name=lld-lorasmoke
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=FAIL
# Prueba de humo del stack de generación: 20 pasos de LoRA SDXL sobre Cotonet.
# Valida en una sola pasada: diffusers+peft+transformers, VAE, dos text encoders,
# added_cond_kwargs (time_ids/pooled) y el guardado del adaptador.
source jobs/common_prelude.sh
"$PY" -c "import torch, diffusers, peft, transformers; print('torch', torch.__version__, '| diffusers', diffusers.__version__, '| peft', peft.__version__, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name(0))"
time "$PY" src/gen/train_lora_sdxl.py --data-dir gen/data/lld_cotonet --output-dir gen/lora/cotonet_smoke \
    --steps 20 --batch 1 --grad-accum 2 --rank 8 --save-every 20 --resolution 1024
echo "[$(date -Is)] ok lora_smoke"
