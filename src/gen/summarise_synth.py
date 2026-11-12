#!/usr/bin/env python3
"""Agrega todos los barridos de síntesis en dos tablas legibles.

Junta `results/tables/{synth_eval,dose,baseline}_*.csv` (una fila por fold × ratio ×
semilla) y escribe:

  results/tables/synth_dose.csv   todas las filas normalizadas (arm, target, protocol, ...)
  results/tables/synth_dose.md    la tabla que va al paper: r=1, LOCO, media ± sd de 3 semillas
  results/synth_eval_summary.csv  resumen media ± sd por arma, clase, protocolo y ratio

El nombre del fichero no siempre dice el arma (el barrido viejo tiene un CSV por
directorio de sintéticas), así que el arma se deduce del nombre con ALIAS y, si el CSV
trae columna `arm`, manda la columna.

Uso: python3 src/gen/summarise_synth.py
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"

# orden de las filas en la tabla del paper y nombre legible
ALIAS = {
    "cropsreal": "difusión (recortes, reales recortados)",
    "crops": "difusión (recortes de hoja)",
    "cotonet": "difusión (recortes de hoja)",
    "frames": "difusión (encuadre completo)",
    "frames3k": "difusión (encuadre, 3k pasos)",
    "inpaint": "inpainting (fondo real)",
    "copypaste": "copiar-pegar hojas reales",
    "synth": "sintético",
    "repeat": "remuestreo de reales",
    "mixup": "mixup",
}
ORDER = ["difusión (recortes, reales recortados)", "difusión (recortes de hoja)",
         "difusión (encuadre completo)",
         "difusión (encuadre, 3k pasos)", "inpainting (fondo real)",
         "copiar-pegar hojas reales", "remuestreo de reales", "mixup"]
TARGETS = {"cotonet": "Cotonet", "thrips": "Thrips", "leafminer": "LeafMiner",
           "aphid": "Aphid"}


def parse_name(p: Path) -> tuple[str, str]:
    # el prefijo synth_eval_ contiene "synth" en la posición 0 y se comería la búsqueda:
    # primero se quitan prefijos y sufijos de protocolo, luego se busca el brazo.
    s = p.stem.lower()
    s = re.sub(r"^(synth_eval|dose|baseline|dbg)_", "", s)
    s = re.sub(r"_(loco|random5)$", "", s)
    target = next((v for k, v in TARGETS.items() if k in s), "Cotonet")
    m = re.search(r"(cropsreal|crops|cotonet|frames3k|frames|inpaint|copypaste|repeat|mixup|synth)", s)
    arm = ALIAS.get(m.group(1), m.group(1)) if m else "sintético"
    return arm, target


def load_dose(tables: Path = T) -> pd.DataFrame:
    """Une los CSV de resultados dose_*/baseline_* en memoria (no escribe nada).

    Lo usan main() (tabla resumen) y las figuras, que leen así los resultados brutos.
    """
    # Sólo el barrido vigente (job arrays del 2026-11-11, 10 semillas). Los CSV sueltos
    # synth_eval_* de las tandas de 1 semilla quedan como histórico y NO se mezclan: sus
    # cifras salen de otra implementación (normalización en CPU) y otra dosis.
    files = sorted(glob.glob(str(tables / "dose_*.csv")) + glob.glob(str(tables / "baseline_*.csv")))
    skip = set()
    frames = []
    for f in files:
        p = Path(f)
        if p.name in skip:
            continue
        d = pd.read_csv(p)
        # En los CSV nuevos `arm` vale "synth" para CUALQUIER directorio de sintéticas
        # (recortes, frames, inpainting, copiar-pegar): el nombre del fichero es la única
        # fuente fiable del brazo. La columna sólo aporta cuando distingue de verdad.
        arm, target = parse_name(p)
        if arm == "sintético" and "arm" in d.columns:
            seen = d.arm.dropna().unique()
            if len(seen) == 1:
                arm = ALIAS.get(seen[0], arm)
        d["arm"] = arm
        d["target"] = target
        d["source"] = p.name
        frames.append(d)
    if not frames:
        raise SystemExit("no hay CSV de síntesis en results/tables")
    df = pd.concat(frames, ignore_index=True)
    # los barridos viejos (synth_eval_copypaste_loco.csv) repiten la misma arma en dos
    # ficheros: se queda la fila con más semillas por (arm,target,protocolo,fold,ratio,seed)
    df = df.sort_values("source")
    df = df.drop_duplicates(subset=["arm", "target", "protocol", "fold", "ratio", "seed"],
                            keep="last")
    return df.sort_values(["target", "arm", "protocol", "fold", "ratio", "seed"])


def main() -> None:
    df = load_dose()
    df.to_csv(T / "synth_dose.csv", index=False)

    agg = (df.groupby(["arm", "target", "protocol", "ratio"])
             .agg(n=("seed", "size"), acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                  f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
                  rec=("target_recall", "mean"), rec_sd=("target_recall", "std"))
             .reset_index())
    agg = agg.round(4)
    agg.to_csv(ROOT / "results" / "synth_eval_summary.csv", index=False)

    # tabla del paper: r = 1, LOCO, folds donde la clase objetivo está en test
    key = agg[(agg.protocol.str.startswith("loco")) & (agg.ratio == 1.0)
              & (agg.rec.notna())]
    key = key.assign(clase=key.arm.map(lambda a: ORDER.index(a) if a in ORDER else 99))
    nseeds = int(df.seed.nunique())
    lines = ["# Dosis-respuesta de síntesis — lectura principal\n",
             "Protocolo LOCO, ratio 1 (tantas sintéticas como reales de la clase en train),",
             f"media ± sd sobre {nseeds} semillas. Sólo folds con la clase objetivo en test.", ""]
    for tgt in [t for t in ["Cotonet", "LeafMiner", "Aphid"] if t in set(key.target)]:
        sub = key[key.target == tgt].sort_values(["clase", "protocol"])
        if not len(sub):
            continue
        lines += [f"## {tgt}\n",
                  "| arma | fold | acc | macro-F1 | recall objetivo |",
                  "| :--- | :--- | ---: | ---: | ---: |"]
        for r in sub.itertuples():
            lines.append(f"| {r.arm} | {r.protocol} | {r.acc:.3f} ± {r.acc_sd:.3f} | "
                         f"{r.f1:.3f} ± {r.f1_sd:.3f} | {r.rec:.3f} ± {r.rec_sd:.3f} |")
        lines.append("")

        dose = agg[(agg.target == tgt) & agg.protocol.str.startswith("loco")]
        piv = dose.pivot_table(index="arm", columns="ratio", values="rec")
        if len(piv):
            lines += [f"Dosis completa (recall de {tgt} por ratio, LOCO):\n",
                      "| arma | " + " | ".join(f"r={c}" for c in piv.columns) + " |",
                      "| :--- | " + " | ".join("---:" for _ in piv.columns) + " |"]
            for arm, row in piv.iterrows():
                lines.append(f"| {arm} | " + " | ".join(
                    "-" if pd.isna(v) else f"{v:.3f}" for v in row.values) + " |")
            lines.append("")

    # techo del pool: si r=2 usa las mismas sintéticas que r=1, la curva satura por
    # tamaño del directorio, no por dosis. Hay que decirlo donde se lee la tabla.
    n_syn = df.drop_duplicates(["arm", "target", "protocol", "fold", "ratio"]) \
              .groupby(["arm", "target", "protocol", "ratio"]).n_synth.max()
    tope = [f"- {a} / {t} / {pr}: r=1 -> {int(n_syn[(a, t, pr, 1.0)])} y r=2 -> "
            f"{int(n_syn[(a, t, pr, 2.0)])} sintéticas"
            for (a, t, pr) in n_syn.index.droplevel("ratio").unique()
            if pr.startswith("loco") and (a, t, pr, 2.0) in n_syn.index
            and n_syn[(a, t, pr, 1.0)] == n_syn[(a, t, pr, 2.0)]]
    if tope:
        lines += ["Nota: en las armas con el techo tocado, los ratios altos son el MISMO",
                  "entrenamiento repetido (el pool sintético se agota); la saturación no es",
                  "un efecto de dosis.\n"] + tope + [""]

    # daño por fold: qué pasa cuando la clase SÍ está en el train (Cotonet en C1-C4)
    lines += ["## Cuándo el sintético resta\n",
              f"Accuracy por fold LOCO con r=0 y r=1 (media de {nseeds} semillas). Fold = campaña",
              "que se saca del train; la clase objetivo sólo está en test en los folds",
              "donde su recall aparece en la tabla anterior.\n"]
    # sólo armas con dosis (mixup no tiene r=0: se quedaría con nan en la columna)
    con_dosis = set(map(tuple, df[df.ratio == 0][["target", "arm", "protocol"]]
                        .drop_duplicates().values.tolist()))
    dd = df[(df.ratio.isin([0.0, 1.0]))
            & df[["target", "arm", "protocol"]].apply(lambda r: tuple(r) in con_dosis, axis=1)]
    pivot = (dd
             .pivot_table(index=["target", "arm", "protocol"], columns="ratio",
                          values="accuracy", aggfunc="mean"))
    if len(pivot):
        lines += ["| clase | arma | fold | r=0 | r=1 |", "| :--- | :--- | :--- | ---: | ---: |"]
        for (tgt, arm, pr), row in pivot.iterrows():
            lines.append(f"| {tgt} | {arm} | {pr} | {row.get(0.0, float('nan')):.3f} | "
                         f"{row.get(1.0, float('nan')):.3f} |")
        lines.append("")

    out = T / "synth_dose.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(df)} filas -> {T / 'synth_dose.csv'}")
    print(f"{(ROOT / 'results' / 'synth_eval_summary.csv').relative_to(ROOT)}, {out.relative_to(ROOT)}")
    print("\n".join(lines[:6]))


if __name__ == "__main__":
    main()
