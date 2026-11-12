#!/usr/bin/env python3
"""C1-e: leaf-only vs background-only protocol (Molhi et al., arXiv:2611.00049).

Three conditions per image, all classified with the same cheap model:
  full         the image as acquired (resized)
  leaf_only    background replaced by its own mean colour  -> only the specimen
  bg_only      leaf pixels replaced by the background mean  -> only the scene
                (paper, grid, lighting, vignetting, note region removed)

A large accuracy gap between bg_only and chance is the "background bias
coefficient" for LLD in its crudest form, and it is computable in minutes with
no GPU. The mask is a colour heuristic, so treat this as a lower bound: a real
segmentation (SAM / Grounded-SAM) will make bg_only *more* informative, not
less.

Note pixels are excluded from both leaf_only and bg_only so this probe measures
the background, not the handwritten label (measured separately in note_probe.py).

Usage: python src/audit/leaf_background_probe.py [--long 192]
Writes results/tables/leaf_background.csv / .md
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from pathlib import Path

from common import CLASS_ORDER, IMG_ROOT, OUT, SHORT, load_meta, md_table


def load_arrays(path, long_side: int):
    im = Image.open(path)
    im.draft("RGB", (long_side, long_side))
    s = max(im.size)
    if s > long_side:
        im = im.resize((max(1, round(im.width * long_side / s)),
                        max(1, round(im.height * long_side / s))), Image.BILINEAR)
    return np.asarray(im.convert("RGB"), dtype=np.float32)


def leaf_mask(a: np.ndarray) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(2), a.min(2)
    green = (g > r * 1.02) & (g > b * 1.02) & (mx - mn > 20)
    # drop bright cream pixels (the note is pale yellow-white, never green)
    green &= ~((r > 150) & (b < r - 20))
    return green


def note_mask(a: np.ndarray) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 140) & (g > 135) & (b > 80) & (b < r - 20) & (g - b > 12) & (np.abs(r - g) < 25)


def feats(x: np.ndarray) -> np.ndarray:
    g = x.mean(2)
    small = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((32, 32), Image.BILINEAR),
                       dtype=np.float32).ravel() / 255.0
    hist, _ = np.histogramdd(x.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256),) * 3)
    hist = (hist / hist.sum()).ravel()
    gy, gx = np.gradient(g)
    mag = np.hypot(gy, gx)
    mh, _ = np.histogram(mag, bins=32, range=(0, 64), density=True)
    return np.concatenate([small, hist, mh]).astype(np.float32)


def load_mask(path, shape) -> np.ndarray:
    """Máscara externa (SAM) llevada al frame del probe por vecino más cercano."""
    m = Image.open(path).convert("L").resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(m) > 127


def conditions(a: np.ndarray, leaf: np.ndarray | None = None):
    leaf = leaf_mask(a) if leaf is None else leaf
    note = note_mask(a)
    bg = ~(leaf | note)
    bg_colour = a[bg].mean(0) if bg.any() else np.array([255, 255, 255], np.float32)
    leaf_only = a.copy()
    leaf_only[~leaf] = bg_colour
    bg_only = a.copy()
    bg_only[leaf] = bg_colour
    bg_only[note] = bg_colour
    return leaf_only, bg_only, leaf.mean(), bg.mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=192)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--masks", default="", help="directorio de máscaras SAM (masks/leaf)")
    ap.add_argument("--tag", default="", help="sufijo de los ficheros de salida")
    args = ap.parse_args()

    meta = load_meta()
    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    X = {"full": [], "leaf_only": [], "bg_only": []}
    y, leaf_frac, bg_frac = [], [], []
    n_masks_used = 0
    for rec in meta.itertuples():
        a = load_arrays(IMG_ROOT.parent / rec.relative_path, args.long)
        leaf = None
        if args.masks:
            mp = Path(args.masks) / f"{rec.image_id}.png"
            if mp.exists():
                leaf = load_mask(mp, a.shape[:2])
                n_masks_used += 1
        leaf_only, bg_only, lf, bf = conditions(a, leaf)
        X["full"].append(feats(a))
        X["leaf_only"].append(feats(leaf_only))
        X["bg_only"].append(feats(bg_only))
        y.append(str(rec.label))
        leaf_frac.append(lf)
        bg_frac.append(bf)
    y = np.array(y)
    seg = pd.DataFrame({"image_id": meta.image_id, "label": y,
                        "leaf_fraction": leaf_frac, "bg_fraction": bg_frac})
    seg.to_csv(tdir / "segmentation_stats.csv", index=False)

    rows, pcrec, pred_rows = [], {}, []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    for cond, feats_ in X.items():
        Xm = np.vstack(feats_)
        pred = np.empty_like(y)
        for tr, te in skf.split(Xm, y):
            clf = make_pipeline(StandardScaler(), LinearSVC(C=0.01, class_weight="balanced",
                                                            max_iter=5000))
            clf.fit(Xm[tr], y[tr])
            pred[te] = clf.predict(Xm[te])
        rows.append({
            "condition": cond,
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(y, pred),
            "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
        })
        pcrec[cond] = recall_score(y, pred, average=None, labels=CLASS_ORDER, zero_division=0)
        pred_rows.append(pd.DataFrame({"image_id": meta.image_id.values, "condition": cond,
                                       "true": y, "pred": pred}))

    pd.concat(pred_rows).to_csv(tdir / f"leaf_background{args.tag}_preds.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(tdir / f"leaf_background{args.tag}.csv", index=False)
    pc = pd.DataFrame({"class": [SHORT[c] for c in CLASS_ORDER], **pcrec})
    pc.round(3).to_csv(tdir / f"leaf_background{args.tag}_per_class.csv", index=False)
    src = (f"Máscara SAM 2 ({n_masks_used}/{len(meta)} imágenes).\n" if args.masks
           else "Máscara de color (cota inferior).\n")
    md = ["Chance 9.1 %, majority 25.0 %.\n", src,
          md_table(res), "", md_table(pc.round(3))]
    (tdir / f"leaf_background{args.tag}.md").write_text("\n".join(md))

    print(res.round(4).to_string(index=False))
    print()
    print(pc.round(3).to_string(index=False))
    print("\nleaf fraction: mean %.3f  median %.3f  min %.3f  max %.3f" % (
        seg.leaf_fraction.mean(), seg.leaf_fraction.median(),
        seg.leaf_fraction.min(), seg.leaf_fraction.max()))


if __name__ == "__main__":
    main()
