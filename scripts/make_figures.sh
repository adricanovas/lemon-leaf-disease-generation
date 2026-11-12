#!/usr/bin/env bash
# Rebuild every paper figure from the raw experiment outputs. No figure is edited by hand and
# no plotted number is typed in the code: the chain is
#
#   results/tables/dose_*.csv      (one CSV per sweep task, written by src/gen/eval_synthetic.py)
#     -> src/gen/summarise_synth.py  -> results/tables/synth_dose.csv
#   results/preds/preds_*.csv      (per-image predictions, eval_synthetic.py --dump-preds)
#     -> src/gen/control_analysis.py -> results/tables/controls.csv
#   both                           -> src/gen/eval_sweep.py -> results/tables/sweep_eval.md
#   -> src/figures/fig_dose_tail.py  (Fig. dose_tail)
#   Lemon/ + masks/leaf/ + results/tables/{note_boxes,segmentation_stats}.csv + gen/samples/
#   -> src/figures/fig_examples.py   (Fig. examples)
#
# Output: PDF in $PAPER_FIG_DIR (default ../Conference-Lemon-imagen-generation/figures),
#         PNG preview in results/figures/.
# Requirements: pip install -r requirements-figures.txt
# fig_examples.py also needs the LLD images (Lemon/), the SAM 2 leaf masks (masks/leaf/, from
# src/audit/leaf_mask_sam.py) and a few synthetic samples per arm (gen/samples/*/png).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python3}

"$PY" src/gen/summarise_synth.py
"$PY" src/gen/control_analysis.py
"$PY" src/gen/eval_sweep.py
"$PY" src/figures/fig_dose_tail.py
"$PY" src/figures/fig_examples.py
