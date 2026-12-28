#!/usr/bin/env bash
#SBATCH --job-name=lld-tail
#SBATCH --partition=gpuMin
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --array=0-23
#SBATCH --output=logs/%x_%A_%a.out
# Tail classes with per-image predictions: (LeafMiner 5 folds + Aphid 3 folds) x 3 arms.
# Copy-paste uses donors that exclude the held-out campaign (jobs/copypaste_folds.sbatch).
# Then: python src/gen/tail_by_campaign.py
source jobs/common_prelude.sh
K=(LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner Aphid Aphid Aphid)
F=(C1 C2 C3 C4 C5 C1 C2 C3)
i=$SLURM_ARRAY_TASK_ID
k=${K[$((i % 8))]}
f=${F[$((i % 8))]}
case $((i / 8)) in
  0) a=copypaste; X=(--arm synth --synth-tag copypaste --synth-per-fold --ratios 0 1) ;;
  1) a=repeat;    X=(--arm repeat --ratios 1) ;;
  2) a=mixup;     X=(--arm mixup --mixup-alpha 0.4 --ratios 1) ;;
esac
"$PY" src/gen/eval_synthetic.py --target "$k" --campaigns "$f" "${X[@]}" --protocol loco \
    --epochs 6 --bs 64 --seeds 42 43 44 45 46 47 48 49 50 51 --dump-preds --dump-all-seeds \
    --cache-prefix gen/cache/lld224 --out "results/tables/tail_${a}_${k}_${f}.csv"
mkdir -p results/preds_tail
mv results/preds/preds_tail_"${a}_${k}_${f}"_*.csv results/preds_tail/
