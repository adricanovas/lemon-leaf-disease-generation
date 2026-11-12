#!/usr/bin/env bash
#SBATCH --job-name=lld-lorachk
#SBATCH --partition=gpuUltra
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
# Humo: con y sin LoRA, misma semilla. Si la imagen no cambia, sale 1 y la cadena se para.
source jobs/common_prelude.sh
exec 2>&1
"$PY" -c "import diffusers, peft; print('diffusers', diffusers.__version__, 'peft', peft.__version__)"
"$PY" src/gen/check_lora.py --lora gen/lora/cotonet/final gen/lora/frames_cotonet/final \
    gen/lora/frames_cotonet_3k/final
