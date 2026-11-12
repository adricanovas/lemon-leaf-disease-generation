#!/usr/bin/env bash
#SBATCH --job-name=lld-smoke
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
# Humo de las tres armas nuevas (repeat, mixup, synth --synth-per-fold) antes de encolar
# el barrido: 1 época, 1 fold, 8 sintéticas. Sale con error si algo no escribe su CSV.
source jobs/common_prelude.sh
exec 2>&1
set -x
C="--epochs 1 --max-folds 1 --protocol loco --campaigns C5 --target Cotonet"
mkdir -p gen/samples/synth_Cotonet_nocampC5/png
ls gen/samples/copypaste_cotonet/png/*.png | head -8 | xargs -I{} ln -sf "$PWD/{}" gen/samples/synth_Cotonet_nocampC5/png/ 2>/dev/null || true
"$PY" src/gen/eval_synthetic.py $C --arm repeat --ratios 0 1 --seeds 42 --out /tmp/sm_repeat.csv
"$PY" src/gen/eval_synthetic.py $C --arm mixup  --ratios 1   --seeds 42 --out /tmp/sm_mixup.csv
"$PY" src/gen/eval_synthetic.py $C --arm synth --synth-tag synth --synth-per-fold \
      --ratios 0 1 --seeds 42 --max-synth 8 --out /tmp/sm_perfold.csv
head -3 /tmp/sm_repeat.csv /tmp/sm_mixup.csv /tmp/sm_perfold.csv
rm -rf gen/samples/synth_Cotonet_nocampC5
echo "[$(date -Is)] ok smoke_arms"
