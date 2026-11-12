#!/usr/bin/env bash
#SBATCH --job-name=lld-notecnn
#SBATCH --partition=gpuMin
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --dependency=afterok:34953
# C1-d en GPU: ResNet18-ImageNet sobre los recortes de la nota a 224 px, 5 folds.
# Depende de note_probe porque lee su note_boxes.csv completo: actualiza el ID del
# --dependency a cada tanda (la ultima fue afterok:34953).
# Coste medido en el job 34932: 5:18 en total (1711 recortes + 5 folds x 8 epocas, 95 s de
# entrenamiento), L4. RAM: MaxRSS medido 15,4 GB en el job 34932 (temporales float32 de numpy +
# contexto CUDA) contra los ~3 GB estimados; con 6 GB pedidos Slurm NO lo mato, asi que
# el limite no protege: pide lo medido. Ojo si se reutiliza este fichero.
# --time = 2x lo medido. El recorte JPEG es de un solo hilo: 2 CPU bastan.
source jobs/common_prelude.sh
"$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0))"
time "$PY" src/audit/note_cnn.py --epochs 8 --batch 64 --folds 5 --backbone resnet18
echo "[$(date -Is)] ok note_cnn"
