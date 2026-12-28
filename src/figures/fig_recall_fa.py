#!/usr/bin/env python3
"""Cotonet recall versus false alarms in the LOCO fold that holds out C5 (Fig. recall_fa).

Input:  results/preds/preds_*_f5_*.csv (per-image predictions, eval_synthetic.py --dump-preds),
        aggregated in memory by control_analysis.load_controls. No plotted value is typed in.
Output: <paper>/figures/recall_fa.png and results/figures/recall_fa.png

Each point is an arm at r=1, mean and sd over 10 seeds. False alarms are the fraction of the
non-Cotonet C5 test images predicted as Cotonet. Recall alone is misleading: 62 % of the C5 test
set is Cotonet, so a model that always predicts Cotonet has recall 1.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from style import COL_W, INK, MUTED, PREDS, save, setup  # añade src/gen al path

from control_analysis import load_controls  # noqa: E402

# panel (a): stem de preds_<stem>_Cotonet_C5_*.csv -> (etiqueta, color, marcador, desplazamiento x/y en pt, ha)
SCATTER = {
    "dose_frames":     ("LoRA, full frame", "#eda100", "v", -4, -11, "right"),
    "dose_frames3k":   ("full frame, 3k steps", "#b07a00", "<", -5, 7, "right"),
    "dose_inpaint":    ("inpainting", "#eb6834", "s", 0, 10, "center"),
    "ctrl_copypaste":  ("copy-paste", "#2a78d6", "o", 0, 10, "center"),
    "ctrl_wrongclass": ("wrong-class\nmontage (control)", "#2a78d6", "o", 6, 0, "left"),
    "dose_crops":      ("LoRA, leaf crops", "#1baf7a", "^", 7, -9, "left"),
    "dose_cropsreal":  ("leaf crops,\ncropped test", "#0e7a54", "^", 7, 9, "left"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preds", default=str(PREDS), help="directorio con preds_*.csv")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    setup()
    controls = load_controls([Path(args.preds)])

    fig, ax_a = plt.subplots(figsize=(COL_W, 2.15))

    # (a) recall de Cotonet frente a falsos positivos en el resto de C5, r=1 (predicciones
    #     por imagen). El recall solo engaña: en C5 el 62 % del test es Cotonet.
    c = controls[controls.ratio == 1.0].copy()
    c["fpr"] = c.fp_to_target / (c.n_test - c.n_target)
    for stem, (lab, col, mk, dx, dy, ha) in SCATTER.items():
        g = c[c.stem == stem]
        if g.empty:
            raise SystemExit(f"faltan predicciones preds_{stem}_* en {args.preds}")
        g = g.assign(fpr=g.fpr*100, target_recall=g.target_recall*100)
        x, y = g.fpr.mean(), g.target_recall.mean()
        ax_a.errorbar(x, y, xerr=g.fpr.std(), yerr=g.target_recall.std(), color=col, marker=mk,
                      ms=4.5, capsize=1.5, elinewidth=0.7, ls="none", zorder=3,
                      mfc="white" if stem == "ctrl_wrongclass" else col)
        ax_a.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.0,
                      ha=ha, va="center", color=INK)
        print(f"  {stem}: recall {y:.3f}  fpr {x:.3f}")
    ax_a.set_xlim(-3, 103)
    ax_a.set_ylim(-3, 114)
    ax_a.set_yticks(range(0,101,20))
    ax_a.set_xlabel("non-Cotonet C5 test images predicted as Cotonet (%)")
    ax_a.set_ylabel("Cotonet recall (%)")
    # modelo sólo-real (r=0), de las mismas predicciones: media sobre todas sus semillas y armas
    c0 = controls[controls.ratio == 0.0]
    x0 = (c0.fp_to_target / (c0.n_test - c0.n_target)).mean()
    y0 = c0.target_recall.mean()
    ax_a.plot([x0], [y0], marker="x", color=MUTED, ms=4, ls="none")
    ax_a.annotate(f"real only ($r$=0): recall {y0:.0f}%, false alarms {x0:.0f}%", (x0, y0),
                  xytext=(5, 8), textcoords="offset points", fontsize=6.0, color=MUTED)
    print(f"  real only: recall {y0:.3f}  fpr {x0:.3f}")

    for p in save(fig, "recall_fa", Path(args.out_dir) if args.out_dir else None, dpi=600):
        print(p)


if __name__ == "__main__":
    main()
