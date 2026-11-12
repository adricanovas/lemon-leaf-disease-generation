#!/usr/bin/env python3
"""¿cuánto baja la accuracy al tapar la nota manuscrita? (condición "nota enmascarada")

Medida directa de la fuga: mismo modelo, mismo split, con la nota visible y con la
nota tapada en blanco. Si la caída es grande, la nota no es sólo decodificable
(note_probe.py): está siendo usada.

Características: las mismas de leaf_background_probe (32×32 gris + histograma 8³ +
histograma de gradiente), LinearSVC. Split aleatorio 5-fold y leave-one-campaign-out.

Uso: python src/audit/note_masked_probe.py
Escribe results/tables/note_masked.csv / .md / _preds.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from common import CLASS_ORDER, IMG_ROOT, OUT, SHORT, load_meta, md_table
from leaf_background_probe import feats, load_arrays
from note_mask_util import note_mask


def whiten_note(a: np.ndarray, box, scale_long: int = 768) -> np.ndarray:
    """Tapa la nota entera (caja crecida ∩ crema, dilatada), no sólo su caja."""
    out = a.copy()
    out[note_mask(a, box, scale_long)] = 255.0
    return out


def main() -> None:
    meta = load_meta()
    boxes = pd.read_csv(OUT / "tables" / "note_boxes.csv").set_index("image_id")
    tdir = OUT / "tables"
    X = {"full": [], "note_masked": []}
    y = []
    for rec in meta.itertuples():
        a = load_arrays(IMG_ROOT.parent / rec.relative_path, 192)
        X["full"].append(feats(a))
        b = boxes.loc[rec.image_id] if rec.image_id in boxes.index else None
        if b is not None and bool(b.note_found):
            a2 = whiten_note(a, (b.x0, b.y0, b.x1, b.y1))
        else:
            a2 = a
        X["note_masked"].append(feats(a2))
        y.append(str(rec.label))
    y = np.array(y)

    rows, pred_rows, pcrec = [], [], {}
    for cond, fl in X.items():
        Xm = np.vstack(fl)
        for scheme in ("random5", "loco"):
            pred = np.empty_like(y)
            if scheme == "random5":
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                for tr, te in skf.split(Xm, y):
                    clf = make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced", max_iter=5000))
                    clf.fit(Xm[tr], y[tr])
                    pred[te] = clf.predict(Xm[te])
            else:
                camp = meta.campaign.astype(str).values
                for c in sorted(set(camp)):
                    te = np.where(camp == c)[0]
                    tr = np.where(camp != c)[0]
                    clf = make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced", max_iter=5000))
                    clf.fit(Xm[tr], y[tr])
                    pred[te] = clf.predict(Xm[te])
            rows.append({"condition": cond, "scheme": scheme,
                         "accuracy": accuracy_score(y, pred),
                         "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
                         "balanced_acc": balanced_accuracy_score(y, pred)})
            pred_rows.append(pd.DataFrame({"image_id": meta.image_id.values, "condition": cond,
                                           "scheme": scheme, "true": y, "pred": pred}))
            if scheme == "random5":
                pcrec[cond] = recall_score(y, pred, average=None, labels=CLASS_ORDER, zero_division=0)
            print(f"  {cond:12s} {scheme:8s} acc {rows[-1]['accuracy']:.4f} "
                  f"f1 {rows[-1]['macro_f1']:.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(tdir / "note_masked.csv", index=False)
    pd.concat(pred_rows).to_csv(tdir / "note_masked_preds.csv", index=False)
    pc = pd.DataFrame({"class": [SHORT[c] for c in CLASS_ORDER], **pcrec})
    pc.round(3).to_csv(tdir / "note_masked_per_class.csv", index=False)
    md = ["Accuracy con la nota visible y con la nota tapada en blanco. Azar 9,1 %, "
          "clase mayoritaria 25,0 %.\n", md_table(res.round(4)), "", md_table(pc.round(3))]
    (tdir / "note_masked.md").write_text("\n".join(md))
    print("\n" + md_table(res.round(4)))


if __name__ == "__main__":
    main()
