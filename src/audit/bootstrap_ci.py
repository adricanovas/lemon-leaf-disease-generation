#!/usr/bin/env python3
"""Intervalos de confianza bootstrap para la auditoría C1.

Dos familias, ambas resampleando IMÁGENES (la unidad experimental, no la celda):

  1. Cobertura (tabla 1): para cada clase, remuestrea sus n imágenes con
     reemplazo y recalcula celdas cubiertas y entropía de campaña. Da el IC del
     número que va al paper, no solo el punto.
  2. Métricas de los probes: lee los `*_preds.csv` que escriben los cuatro
     probes (una predicción out-of-fold por imagen) y remuestrea imágenes para
     accuracy, macro-F1 y balanced accuracy.

Uso: python src/audit/bootstrap_ci.py [--boots 2000]
Escribe results/tables/ci.csv y ci.md
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from common import ATTRS, CLASS_ORDER, OUT, SHORT, entropy, load_meta, md_table

SEED = 42


def pct(v: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def boot_coverage(meta: pd.DataFrame, boots: int, rng: np.random.Generator) -> pd.DataFrame:
    cells = meta[ATTRS].astype(str).agg("|".join, axis=1)
    n_cells = cells.nunique()
    rows = []
    for cls in CLASS_ORDER:
        sub = meta[meta.label == cls]
        if sub.empty:
            continue
        sub_cells = cells[sub.index]
        camp = sub.campaign.astype(str).values
        levels = meta.campaign.astype(str).nunique()
        cov = np.empty(boots)
        h = np.empty(boots)
        n = len(sub)
        idx_all = np.arange(n)
        for b in range(boots):
            idx = rng.choice(idx_all, n, replace=True)
            cov[b] = sub_cells.iloc[idx].nunique() / n_cells * 100
            counts = pd.Series(camp[idx]).value_counts().values
            h[b] = entropy(counts, levels)
        lo, hi = pct(cov)
        hlo, hhi = pct(h)
        rows.append({"class": SHORT[cls], "n": n,
                     "cells": int(sub_cells.nunique()),
                     "coverage_%": sub_cells.nunique() / n_cells * 100,
                     "coverage_lo": lo, "coverage_hi": hi,
                     "H_campaign": entropy(pd.Series(camp).value_counts().values, levels),
                     "H_campaign_lo": hlo, "H_campaign_hi": hhi})
    return pd.DataFrame(rows)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro", zero_division=0),
            balanced_accuracy_score(y_true, y_pred))


def boot_metrics(df: pd.DataFrame, boots: int, rng: np.random.Generator) -> dict:
    y, p = df.true.values, df.pred.values
    n = len(y)
    base = _metrics(y, p)
    draws = np.empty((boots, 3))
    for b in range(boots):
        idx = rng.integers(0, n, n)
        draws[b] = _metrics(y[idx], p[idx])
    out = {"n": n, "accuracy": base[0], "macro_f1": base[1], "balanced_acc": base[2]}
    for j, k in enumerate(("accuracy", "macro_f1", "balanced_acc")):
        lo, hi = pct(draws[:, j])
        out[f"{k}_lo"], out[f"{k}_hi"] = lo, hi
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boots", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    tdir = OUT / "tables"
    meta = load_meta()

    cov = boot_coverage(meta, args.boots, rng)
    cov.to_csv(tdir / "coverage_ci.csv", index=False)

    # --- métricas de los probes, por fichero de predicciones ---
    specs = [
        ("zero_pixel", ["model", "scheme"], "zero_pixel_preds.csv", ["model", "scheme"]),
        ("note_probe", ["-"], "note_probe_preds.csv", []),
        ("note_cnn", ["-"], "note_cnn_preds.csv", []),
        ("leaf_background", ["condition"], "leaf_background_preds.csv", ["condition"]),
        ("leaf_background_sam", ["condition"], "leaf_background_sam_preds.csv", ["condition"]),
    ]
    metric_rows = []
    for name, _, fname, keys in specs:
        f = tdir / fname
        if not f.exists():
            print(f"  (falta {fname}, se omite)")
            continue
        d = pd.read_csv(f)
        groups = d.groupby(keys, observed=True) if keys else [("-", d)]
        for key, sub in groups:
            r = boot_metrics(sub, args.boots, rng)
            label = key if isinstance(key, str) else " | ".join(str(k) for k in np.atleast_1d(key))
            r.update({"probe": name, "config": label})
            metric_rows.append(r)
            print(f"  {name:16s} {label:28s} acc {r['accuracy']:.3f} "
                  f"[{r['accuracy_lo']:.3f}, {r['accuracy_hi']:.3f}]")
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(tdir / "metrics_ci.csv", index=False)

    # --- fracción de hoja ---
    seg = pd.read_csv(tdir / "segmentation_stats.csv")
    lf = seg.leaf_fraction.values
    draws = np.array([lf[rng.integers(0, len(lf), len(lf))].mean() for _ in range(args.boots)])
    llo, lhi = pct(draws)
    leaf = pd.DataFrame([{"metric": "leaf_fraction_mean", "value": lf.mean(),
                          "lo": llo, "hi": lhi, "n": len(lf)}])

    ci = pd.concat([cov.assign(table="coverage"), leaf.assign(table="leaf")],
                   ignore_index=True)
    ci.to_csv(tdir / "ci.csv", index=False)

    md = [f"# Intervalos de confianza bootstrap (2,5-97,5 %, {args.boots} remuestreos de imágenes)\n",
          "## Cobertura por clase\n",
          md_table(cov.round(3)),
          "\n## Métricas de los probes (una predicción out-of-fold por imagen)\n",
          md_table(metrics[["probe", "config", "n", "accuracy", "accuracy_lo", "accuracy_hi",
                            "macro_f1", "macro_f1_lo", "macro_f1_hi",
                            "balanced_acc", "balanced_acc_lo", "balanced_acc_hi"]].round(3))
          if not metrics.empty else "_sin ficheros de predicciones: relanza los probes._",
          "\n## Fracción de hoja\n",
          md_table(leaf.round(3))]
    (tdir / "ci.md").write_text("\n".join(md))
    print("\n" + md_table(cov.round(3)))
    print("\n" + md_table(leaf.round(3)))


if __name__ == "__main__":
    main()
