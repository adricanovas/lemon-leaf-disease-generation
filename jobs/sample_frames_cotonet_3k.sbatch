#!/usr/bin/env bash
#SBATCH --job-name=lld-sampfrm3k
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Muestreo del LoRA de ENCUADRE COMPLETO de Cotonet: 2 por prompt, PNG + JPEG
# re-codificado con la calidad del dispositivo (Q100 Sony / Q95 Pixel).
source jobs/common_prelude.sh
time "$PY" src/gen/sample_lora.py --lora gen/lora/frames_cotonet_3k/final \
    --prompts gen/data/lld_frames_cotonet/metadata.jsonl --out gen/samples/frames_cotonet_3k \
    --per-prompt 2 --steps 30 --guidance 5.0 --size 1024
echo "[$(date -Is)] ok sample_frames_cotonet"
