#!/usr/bin/env bash
#SBATCH --job-name=lld-sammask
#SBATCH --partition=gpuMin
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# C1-e v2: máscara de hoja con SAM 2.1 (hiera-tiny) en las 1.863 imágenes.
# Sustituye el heurístico de color; luego se relanza leaf_background_probe --masks.
# Medido: 0,45 s/imagen en H100 (0,72 en la primera, con el calentamiento) -> ~14 min
# para 1.863. --time = 3x. En gpuMin (L4) tarda algo más pero la cola estaba llena.
source jobs/common_prelude.sh
"$PY" -c "import torch; print('torch', torch.__version__, '|', torch.cuda.get_device_name(0))"
time "$PY" src/audit/leaf_mask_sam.py --long 768 --ppside 16 --size tiny "$@"
echo "[$(date -Is)] ok leaf_mask_sam"
