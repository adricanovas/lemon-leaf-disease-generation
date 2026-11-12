#!/usr/bin/env python3
"""Fig. dosis-respuesta (Cotonet, LOCO C5) y transferencia a la cola (LeafMiner, Aphid).

Entradas: los CSV de resultados tal cual salen de los experimentos:
          results/tables/dose_*.csv (una fila por fold, r y semilla; src/gen/eval_synthetic.py) y
          results/preds/preds_*_f5_*.csv (predicción por imagen, --dump-preds). Se agregan en
          memoria con summarise_synth.load_dose y control_analysis.load_controls: no se escribe
          ningún CSV intermedio y ningún número está escrito a mano.
Salida:  <paper>/figures/dose_tail.png y results/figures/dose_tail.png

(a) recall de Cotonet frente a la fracción de imágenes NO Cotonet de C5 predichas como Cotonet,
    r=1, media ± sd de 10 semillas, en el único fold con Cotonet en test (LOCO C5), calculado
    desde las predicciones por imagen. El recall solo engaña: el 62 %
    del test de C5 es Cotonet y un modelo que lo predice todo como Cotonet tiene recall 1.
(b) recall de la clase objetivo a r=1 en LeafMiner y Aphid (folds LOCO con la clase en test), donantes
    sin la campaña de test; la raya negra es el modelo sólo-real (r=0), el mismo para las
    tres armas y calculado como en src/gen/eval_sweep.py (filas r=0, media por fold y semilla). Barras: media,
    bigotes: sd sobre folds x semillas.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from style import ARMS, COL_W, INK, MUTED, PREDS, TABLES, save, setup  # añade src/gen al path

from control_analysis import load_controls  # noqa: E402
from summarise_synth import load_dose  # noqa: E402

TAIL_ARMS = ["copiar-pegar hojas reales", "remuestreo de reales", "mixup"]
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
TAIL = [("LeafMiner", "Leaf miner"), ("Aphid", "Aphid")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", default=str(TABLES), help="directorio con dose_*.csv")
    ap.add_argument("--preds", default=str(PREDS), help="directorio con preds_*.csv")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    setup()
    d = load_dose(Path(args.tables))
    controls = load_controls([Path(args.preds)])

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(COL_W, 4.6),
                                     gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.55})

    # (a) recall de Cotonet frente a falsos positivos en el resto de C5, r=1 (predicciones
    #     por imagen). El recall solo engaña: en C5 el 62 % del test es Cotonet.
    c = controls[controls.ratio == 1.0].copy()
    c["fpr"] = c.fp_to_target / (c.n_test - c.n_target)
    for stem, (lab, col, mk, dx, dy, ha) in SCATTER.items():
        g = c[c.stem == stem]
        if g.empty:
            raise SystemExit(f"faltan predicciones preds_{stem}_* en {args.preds}")
        x, y = g.fpr.mean(), g.target_recall.mean()
        ax_a.errorbar(x, y, xerr=g.fpr.std(), yerr=g.target_recall.std(), color=col, marker=mk,
                      ms=4.5, capsize=1.5, elinewidth=0.7, ls="none", zorder=3,
                      mfc="white" if stem == "ctrl_wrongclass" else col)
        ax_a.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.0,
                      ha=ha, va="center", color=INK)
        print(f"  {stem}: recall {y:.3f}  fpr {x:.3f}")
    ax_a.set_xlim(-0.03, 1.03)
    ax_a.set_ylim(-0.03, 1.08)
    ax_a.set_xlabel("non-Cotonet C5 test images predicted as Cotonet")
    ax_a.set_ylabel("Cotonet recall")
    # modelo sólo-real (r=0), de las mismas predicciones: media sobre todas sus semillas y armas
    c0 = controls[controls.ratio == 0.0]
    x0 = (c0.fp_to_target / (c0.n_test - c0.n_target)).mean()
    y0 = c0.target_recall.mean()
    ax_a.plot([x0], [y0], marker="x", color=MUTED, ms=4, ls="none")
    ax_a.annotate(f"real only ($r$=0): recall {y0:.2f}, false alarms {x0:.2f}", (x0, y0),
                  xytext=(5, 8), textcoords="offset points", fontsize=6.0, color=MUTED)
    print(f"  real only: recall {y0:.3f}  fpr {x0:.3f}")
    ax_a.set_title("(a) Cotonet, C5 held out, $r$=1: recall vs. false alarms", loc="left")

    # (b) cola: r=1 frente a sólo-real, por brazo
    loco = d[d.protocol.str.startswith("loco")]
    n_folds = {}
    width = 0.24
    for i, (cls, cname) in enumerate(TAIL):
        sub = loco[loco.target == cls]
        n_folds[cls] = sub.fold.nunique()
        # misma línea base que src/gen/eval_sweep.py: todas las filas r=0, media por (fold, semilla)
        base = sub[sub.ratio == 0.0].groupby(["fold", "seed"]).target_recall.mean().mean()
        half = 1.5 * width + 0.06
        ax_b.plot([i - half, i + half], [base, base], color=INK, lw=1.4, zorder=4,
                  label="real only ($r$=0)" if i == 0 else None)
        print(f"  {cls}: real only {base:.3f}", end="")
        for j, arm in enumerate(TAIL_ARMS):
            s = sub[sub.arm == arm]
            r1 = s[s.ratio == 1.0].target_recall
            print(f" | {ARMS[arm][0]} {r1.mean():.3f}", end="")
            lab, col, *_ = ARMS[arm]
            x = i + (j - 1) * (width + 0.03)
            ax_b.bar(x, r1.mean(), width, color=col, label=lab if i == 0 else None, zorder=2)
            ax_b.errorbar(x, r1.mean(), yerr=r1.std(), color=INK, lw=0, elinewidth=0.6,
                          capsize=1.5, zorder=3)
    print()
    ax_b.set_xticks(range(len(TAIL)), [f"{n} ({n_folds[c]} LOCO folds)"
                                       for c, n in TAIL])
    ax_b.set_ylabel("target-class recall")
    ax_b.set_ylim(0, 1.0)
    ax_b.grid(axis="x", visible=False)
    ax_b.set_title("(b) Tail classes, $r$=1, donors exclude the test campaign", loc="left")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4, columnspacing=0.8,
                handlelength=1.4, handletextpad=0.4)

    for p in save(fig, "dose_tail", Path(args.out_dir) if args.out_dir else None, dpi=600):
        print(p)


if __name__ == "__main__":
    main()
