#!/usr/bin/env bash
#SBATCH --job-name=lld-samsmoke
#SBATCH --partition=gpuMin
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# C1-e v2: prueba de humo: 6 imágenes para medir s/imagen y validar la selección de máscara.
# Sustituye el heurístico de color; luego se relanza leaf_background_probe --masks.
# Tiempo: se fija tras medir 6 imágenes con jobs/leaf_mask_smoke.sbatch.
source jobs/common_prelude.sh
"$PY" -c "import torch; print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))"
time "$PY" src/audit/leaf_mask_sam.py --long 768 --ppside 16 --size tiny --limit 6
echo "[$(date -Is)] ok leaf_mask_sam"
