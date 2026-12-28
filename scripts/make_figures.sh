#!/usr/bin/env bash
# Rebuild every paper figure (PNG) from the raw experiment outputs. No figure is edited by hand,
# no plotted number is typed in the code and no intermediate CSV is written for the figures:
#
#   results/preds/preds_*.csv      (per-image predictions, eval_synthetic.py --dump-preds)
#     -> src/figures/fig_recall_fa.py  (Fig. recall_fa; aggregates in memory with
#        control_analysis.load_controls)
#   Lemon/ + masks/leaf/ + results/tables/{note_boxes,segmentation_stats}.csv + gen/samples/
#     -> src/figures/fig_examples.py   (Fig. examples)
#
# Output: PNG in $PAPER_FIG_DIR (default ../Conference-Lemon-imagen-generation/figures)
#         and a copy in results/figures/.
# Requirements: pip install -r requirements-figures.txt
# fig_examples.py also needs the LLD images (Lemon/), the SAM 2 leaf masks (masks/leaf/, from
# src/audit/leaf_mask_sam.py) and a few synthetic samples per arm (gen/samples/*/png).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}

"$PY" src/figures/fig_recall_fa.py
"$PY" src/figures/fig_examples.py

# Table of the tail classes per held-out campaign (results/preds_tail/ -> results/tables/)
"$PY" src/gen/tail_by_campaign.py
