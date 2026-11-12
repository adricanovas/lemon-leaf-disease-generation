#!/usr/bin/env python3
"""Evaluación estadística del barrido de síntesis (10 semillas).

Lee `results/tables/synth_dose.csv` y produce `results/tables/sweep_eval.md` con:

  - Cotonet LOCO C5: cada arma contra "sólo real" (r=0), pareado por semilla.
  - La curva de dosis: cada ratio contra r=0, pareado por semilla.
  - Clases de la cola (LeafMiner, Aphid): cada arma contra r=0, pareado por (fold, semilla).
  - El precio de inyectar una clase que el test no tiene (folds C1-C4 de Cotonet).

Todo pareado: la comparación válida es misma semilla (y mismo fold), no medias sueltas.
Con n=10 el p-valor de Wilcoxon está acotado (mínimo 2/2^10 ≈ 0,002), así que se reporta
también el tamaño del efecto (d de Cohen pareado) y la diferencia media con su IC bootstrap.

Uso: python3 src/gen/eval_sweep.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import warnings
from scipy import stats

from summarise_synth import load_dose

warnings.filterwarnings("ignore", category=RuntimeWarning)   # wilcoxon con diffs idénticas

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni: con 5-6 comparaciones por tabla, sin corregir se cuela un falso
    positivo con probabilidad ~25 %."""
    order = np.argsort(pvals)
    m, out, prev = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        p = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, p)
        out[i] = prev
    return out


def paired(a: pd.Series, b: pd.Series) -> dict:
    d = (a.values - b.values).astype(float)
    n = len(d)
    sd = d.std(ddof=1)
    try:
        w = stats.wilcoxon(a.values, b.values)
        pw = float(w.pvalue)
    except ValueError:            # todas las diferencias son cero
        pw = 1.0
    pt = float(stats.ttest_rel(a.values, b.values).pvalue)
    # IC bootstrap de la diferencia media (remuestreando pares)
    rng = np.random.default_rng(0)
    boots = [d[rng.integers(0, n, n)].mean() for _ in range(5000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n": n, "diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "d": float(d.mean() / sd) if sd else np.nan, "p_wilcoxon": pw, "p_t": pt,
            "wins": int((d > 0).sum())}


def fmt(r: dict) -> str:
    return (f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | d={r['d']:+.1f} | "
            f"{r['p_wilcoxon']:.4f} | {r['wins']}/{r['n']}")


def tabla(d: pd.DataFrame, filtro, base_filtro, metrica: str, pareado_por: list[str]):
    """Compara cada arma/ratio (filas de `filtro`) contra la línea base, pareando por
    `pareado_por`. Devuelve filas de tabla markdown y los p-valores sin corregir."""
    base = d[base_filtro].set_index(pareado_por)[metrica]
    filas, ps = [], []
    for clave in filtro.index.unique():
        sub = filtro.loc[[clave]] if not isinstance(clave, tuple) else filtro.loc[[clave]]
        sub = sub.set_index(pareado_por)[metrica]
        comun = base.index.intersection(sub.index)
        if len(comun) < 5:
            continue
        r = paired(sub.loc[comun], base.loc[comun])
        filas.append((clave, r))
        ps.append(r["p_wilcoxon"])
    for (clave, r), ph in zip(filas, holm(ps)):
        r["p_holm"] = ph
    return filas


def main() -> None:
    d = load_dose(T)  # CSV brutos dose_*.csv, unidos en memoria
    L = ["# Evaluación del barrido de síntesis (10 semillas)\n",
         "Pareado por semilla (y por fold cuando hay varios). `diff` = arma − línea base,",
         "IC 95 % bootstrap de la diferencia media; `d` = Cohen pareado; p de Wilcoxon",
         "corregido con Holm dentro de cada tabla. Mínimo p alcanzable con n=10: 0,002.\n"]

    # ---------- Cotonet LOCO C5 ----------
    cot = d[(d.target == "Cotonet") & (d.fold == 5) & (d.protocol == "loco:C5")]
    r0 = cot[cot.ratio == 0]
    base = r0.groupby("seed")[["accuracy", "macro_f1", "target_recall"]].mean()
    L += ["## Cotonet, LOCO C5 (r = 1)\n",
          "| arma | Δ accuracy | Δ recall Cotonet |", "| :--- | :--- | :--- |"]
    armas = [a for a in cot.arm.unique()]
    filas_rec, ps = [], []
    for a in armas:
        x = cot[(cot.arm == a) & (cot.ratio == 1)].groupby("seed")[
            ["accuracy", "macro_f1", "target_recall"]].mean()
        if len(x) < 5:
            continue
        ra = paired(x.accuracy, base.loc[x.index, "accuracy"])
        rr = paired(x.target_recall.fillna(0), base.loc[x.index, "target_recall"].fillna(0))
        filas_rec.append((a, ra, rr))
        ps.append(rr["p_wilcoxon"])
    for (a, ra, rr), ph in zip(filas_rec, holm(ps)):
        L.append(f"| {a} | {fmt(ra)} | {fmt(rr)} (p_Holm={ph:.3f}) |")

    # ---------- dosis ----------
    L += ["\n## Dosis en Cotonet C5 (cada ratio contra r=0, recall de Cotonet)\n",
          "| arma | " + " | ".join(f"r={r}" for r in [0.25, 0.5, 1.0, 2.0, 4.0]) + " |",
          "| :--- | " + " | ".join("---:" for _ in range(5)) + " |"]
    for a in armas:
        celdas = []
        for r in [0.25, 0.5, 1.0, 2.0, 4.0]:
            x = cot[(cot.arm == a) & (cot.ratio == r)]
            if not len(x):
                celdas.append("–")
                continue
            x = x.groupby("seed").target_recall.mean().fillna(0)
            b = base.loc[x.index, "target_recall"].fillna(0)
            pr = paired(x, b)
            celdas.append(f"{pr['diff']:+.2f} (d={pr['d']:+.1f})")
        L.append(f"| {a} | " + " | ".join(celdas) + " |")

    # ---------- cola ----------
    L += ["\n## Clases de la cola, LOCO, r=1 contra r=0 (pareado por fold y semilla)\n",
          "| clase | arma | Δ accuracy | Δ recall objetivo | r=0 → r=1 (recall) |",
          "| :--- | :--- | :--- | :--- | ---: |"]
    for clase in ["LeafMiner", "Aphid"]:
        sub = d[(d.target == clase) & d.protocol.str.startswith("loco")]
        b = (sub[sub.ratio == 0].groupby(["fold", "seed"]).target_recall.mean())
        filas, ps = [], []
        for a in [x for x in sub.arm.unique()]:
            x = (sub[(sub.arm == a) & (sub.ratio == 1)]
                 .groupby(["fold", "seed"])[["accuracy", "target_recall"]].mean())
            if not len(x):
                continue
            comun = b.index.intersection(x.index)
            rr = paired(x.loc[comun].target_recall.fillna(0), b.loc[comun].fillna(0))
            ba = sub[sub.ratio == 0].groupby(["fold", "seed"]).accuracy.mean()
            ra = paired(x.loc[comun].accuracy, ba.loc[comun])
            filas.append((a, ra, rr, b.loc[comun].fillna(0).mean(),
                          x.loc[comun].target_recall.mean()))
            ps.append(rr["p_wilcoxon"])
        for (a, ra, rr, m0, m1), ph in zip(filas, holm(ps)):
            L.append(f"| {clase} | {a} | {fmt(ra)} | {fmt(rr)} | {m0:.3f} → {m1:.3f} "
                     f"(p_Holm={ph:.3f}) |")

    # ---------- precio de la clase ausente ----------
    L += ["\n## Precio de inyectar una clase que el test no contiene (Cotonet en C1-C4)\n",
          "| arma | fold | accuracy r=0 | r=1 | Δ |", "| :--- | :--- | ---: | ---: | ---: |"]
    cot_all = d[(d.target == "Cotonet") & d.protocol.str.startswith("loco")]
    # folds sin Cotonet en test, leídos de los datos (no de una lista fija)
    absent = cot_all[cot_all.target_n_test == 0]
    for a in sorted(absent.arm.unique()):
        sub = absent[absent.arm == a]
        for f in sorted(sub.fold.unique()):
            if not ((sub.fold == f) & (sub.ratio == 0)).any():
                continue
            x = sub[(sub.fold == f) & (sub.ratio == 1)].accuracy.mean()
            y = sub[(sub.fold == f) & (sub.ratio == 0)].accuracy.mean()
            L.append(f"| {a} | C{f} | {y:.3f} | {x:.3f} | {x - y:+.3f} |")

    # ---------- aleatorio vs LOCO ----------
    L += ["\n## El protocolo de la literatura no distingue nada (5-fold aleatorio, Cotonet)\n",
          "| arma | accuracy r=0 | accuracy r=1 | Δ |", "| :--- | ---: | ---: | ---: |"]
    for a in d[d.protocol == "random5"].arm.unique():
        sub = d[(d.protocol == "random5") & (d.arm == a)]
        x = sub[sub.ratio == 1].accuracy.mean()
        y = sub[sub.ratio == 0].accuracy.mean()
        L.append(f"| {a} | {y:.3f} | {x:.3f} | {x - y:+.3f} |")

    # ---------- variabilidad ----------
    L += ["\n## Variabilidad entre semillas (Cotonet C5, recall, r=1)\n",
          "| arma | min | mediana | max | rango |", "| :--- | ---: | ---: | ---: | ---: |"]
    for a in armas:
        x = cot[(cot.arm == a) & (cot.ratio == 1)].target_recall
        if len(x):
            L.append(f"| {a} | {x.min():.3f} | {x.median():.3f} | {x.max():.3f} | "
                     f"{x.max() - x.min():.3f} |")

    out = T / "sweep_eval.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
