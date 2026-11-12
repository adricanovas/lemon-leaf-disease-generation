#!/usr/bin/env python3
"""Controles del montaje y métricas del fold LOCO C5 a partir de las predicciones por imagen.

Responde a dos objeciones de la revisión:
  1. ¿El recall de Cotonet es el síntoma o el collage? -> montaje de CLASE EQUIVOCADA (hojas
     de Thrips de C5 con el mismo collage, etiquetadas Cotonet): si su "recall de Cotonet" es
     alto, el clasificador aprende el collage / la hoja de C5, no la lesión.
  2. ¿Cuánto cuesta? -> precisión de Cotonet, falsos positivos por clase (qué fracción de cada
     clase real de C5 acaba predicha como Cotonet) y exactitud en las imágenes NO Cotonet.
     En C5 el 62 % del test es Cotonet, así que la accuracy global del fold es casi el recall
     de Cotonet; la exactitud sobre el resto separa las dos cosas.

Entrada: results/preds/preds_<stem>_f5_r<r>_s<seed>.csv (eval_synthetic.py --dump-preds
         --dump-all-seeds), con stem ctrl_* (controles) o dose_*_Cotonet_C5 (armas v2).
Salida:  results/tables/controls.csv (una fila por arma x ratio x semilla) y controls.md
Uso:     python src/gen/control_analysis.py [--glob 'preds_*_f5_*_s*.csv']
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PREDS = ROOT / "results" / "preds"
T = ROOT / "results" / "tables"
TARGET = "Cotonet"
NAMES = {
    "ctrl_copypaste": "copy-paste (real Cotonet leaves)",
    "ctrl_wrongclass": "wrong-class montage (Thrips leaves, labelled Cotonet)",
    "ctrl_inpaint": "inpainting",
    "dose_crops": "SDXL LoRA, leaf crops",
    "dose_frames": "SDXL LoRA, full frame",
    "dose_frames3k": "SDXL LoRA, full frame 3k",
    "dose_inpaint": "inpainting (LoRA)",
    "dose_cropsreal": "SDXL LoRA, crops, same domain",
}
PAT = re.compile(r"preds_(?P<stem>.+?)_f(?P<fold>\d+)_r(?P<r>[\d.]+)(?:_s(?P<seed>\d+))?\.csv$")


def metrics(df: pd.DataFrame) -> dict:
    t, p = df.true.astype(str), df.pred.astype(str)
    is_t, pr_t = t == TARGET, p == TARGET
    out = {
        "n_test": len(df), "n_target": int(is_t.sum()),
        "accuracy": float((t == p).mean()),
        "target_recall": float((pr_t & is_t).sum() / max(is_t.sum(), 1)),
        "target_precision": float((pr_t & is_t).sum() / pr_t.sum()) if pr_t.sum() else np.nan,
        "acc_non_target": float((t[~is_t] == p[~is_t]).mean()),
        "fp_to_target": int((pr_t & ~is_t).sum()),
    }
    # balanced accuracy sobre las clases presentes en test
    out["balanced_acc"] = float(np.mean([(p[t == c] == c).mean() for c in sorted(t.unique())]))
    for c in sorted(t[~is_t].unique()):
        out[f"fp_rate_{c}"] = float((p[t == c] == TARGET).mean())
    return out


def load_controls(dirs=(PREDS,), pattern: str = "preds_*_f5_*.csv") -> pd.DataFrame:
    """Métricas por (brazo, r, semilla) calculadas en memoria desde las predicciones por imagen."""
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob(pattern)):
            m = PAT.search(f.name)
            if not m:
                continue
            stem = re.sub(r"_Cotonet_C5$", "", m["stem"])
            rows.append({"arm": NAMES.get(stem, stem), "stem": stem, "fold": int(m["fold"]),
                         "ratio": float(m["r"]), "seed": int(m["seed"] or -1),
                         **metrics(pd.read_csv(f))})
    if not rows:
        raise SystemExit(f"sin predicciones que casen con {pattern} en {list(dirs)}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glob", default="preds_*_f5_*.csv")
    ap.add_argument("--dirs", nargs="*", default=[str(PREDS)])
    args = ap.parse_args()
    df = load_controls(args.dirs, args.glob)
    df.to_csv(T / "controls.csv", index=False)

    cols = ["accuracy", "balanced_acc", "target_recall", "target_precision", "acc_non_target",
            "fp_to_target"] + sorted(c for c in df.columns if c.startswith("fp_rate_"))
    g = df.groupby(["arm", "ratio"])
    mean, sd, n = g[cols].mean(), g[cols].std(), g.size()
    lines = ["# Controles del montaje y métricas de LOCO C5", "",
             "Media ± sd sobre semillas (n = semillas). Test: C5 (225 Cotonet + 138 de otras clases).",
             "`fp_rate_<clase>` = fracción de esa clase real predicha como Cotonet.", "",
             "| arma | r | n | " + " | ".join(cols) + " |",
             "| :--- | ---: | ---: | " + " | ".join("---:" for _ in cols) + " |"]
    for (arm, r), row in mean.iterrows():
        cells = [f"{row[c]:.3f} ± {sd.loc[(arm, r), c]:.3f}" if c != "fp_to_target"
                 else f"{row[c]:.1f}" for c in cols]
        lines.append(f"| {arm} | {r:g} | {n[(arm, r)]} | " + " | ".join(cells) + " |")
    (T / "controls.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
