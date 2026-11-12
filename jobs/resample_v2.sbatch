#!/usr/bin/env bash
#SBATCH --job-name=lld-resample
#SBATCH --partition=gpuUltra
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x_%A_%a.out
# Re-muestreo con el LoRA cargado de verdad (lora_util.py). Mismos prompts, pasos, guidance y
# semillas que la primera tanda; salida en directorios *_v2 para no pisar la tanda inválida.
#   0 recortes (LoRA cotonet)   1 encuadre 1k   2 encuadre 3k   3 inpainting (LoRA cotonet)
source jobs/common_prelude.sh
exec 2>&1
case "$SLURM_ARRAY_TASK_ID" in
  0) "$PY" src/gen/sample_lora.py --lora gen/lora/cotonet/final \
       --prompts gen/data/lld_cotonet/metadata.jsonl --out gen/samples/cotonet_v2 \
       --per-prompt 2 --steps 30 --guidance 5.0 --size 1024 ;;
  1) "$PY" src/gen/sample_lora.py --lora gen/lora/frames_cotonet/final \
       --prompts gen/data/lld_frames_cotonet/metadata.jsonl --out gen/samples/frames_cotonet_v2 \
       --per-prompt 2 --steps 30 --guidance 5.0 --size 1024 ;;
  2) "$PY" src/gen/sample_lora.py --lora gen/lora/frames_cotonet_3k/final \
       --prompts gen/data/lld_frames_cotonet/metadata.jsonl --out gen/samples/frames_cotonet_3k_v2 \
       --per-prompt 2 --steps 30 --guidance 5.0 --size 1024 ;;
  3) "$PY" src/gen/make_inpaint.py --n 448 --out gen/samples/inpaint_cotonet_v2/png \
       --lora gen/lora/cotonet/final --target Cotonet --exclude-campaign C5 --steps 30 ;;
esac
echo "[$(date -Is)] ok resample_v2 $SLURM_ARRAY_TASK_ID"
