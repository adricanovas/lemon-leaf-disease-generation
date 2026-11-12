#!/usr/bin/env python3
"""C1-d: the handwritten note is a literal label leak -- measure it.

Every LLD image carries a yellow sticky note with the class name written in
Spanish. This script
  1. locates the note (bright-yellow, high-saturation blob) and writes its
     bounding box to results/tables/note_boxes.csv -- this is the mask that the
     generation pipeline and the "note-masked" evaluation condition need;
  2. trains a classifier on the note crop ALONE (40x40 grey + edge map,
     no leaf pixels at all) to quantify how much of the label is readable
     from the annotation itself.

Note: this is a CPU proxy for the CNN version to run on the cluster; the point
is the order of magnitude, not the exact number.

Usage: python src/audit/note_probe.py [--limit N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CLASS_ORDER, IMG_ROOT, OUT, SHORT, load_meta, md_table

# The notes are pale cream sticky notes (R~G~205, B~150), not saturated yellow:
# thresholds are on that, and a saturated-yellow rule misses ~half of them.
MAX_DECODE = 768        # work at <=768 px on the long side
NOTE_FRAC_MIN = 0.0015  # note must cover >=0.15 % of the frame
CELL_PURITY_MIN = 0.70  # densest pooled cell must be >=70 % note pixels


def load_small(path: Path, long_side: int = MAX_DECODE) -> Image.Image:
    im = Image.open(path)
    im.draft("RGB", (long_side, long_side))  # cheap reduced JPEG decode
    if max(im.size) > long_side:
        im = im.resize((max(1, round(im.width * long_side / max(im.size))),
                        max(1, round(im.height * long_side / max(im.size)))),
                       Image.BILINEAR)
    return im.convert("RGB")


def cream_mask(im: Image.Image) -> np.ndarray:
    """Pale-yellow note pixels: bright, R~G, blue clearly lower than R."""
    a = np.asarray(im, dtype=np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((r > 140) & (g > 135) & (b > 80) & (b < r - 20)
            & (g - b > 12) & (np.abs(r - g) < 25))


def largest_blob_bbox(mask: np.ndarray):
    """Bounding box of the densest yellow region via coarse grid pooling.

    Avoids a scipy dependency: pool the mask into a 50x50 grid, take the
    connected set of the densest cell with its neighbours, and return the
    bbox of the original pixels inside that neighbourhood.
    """
    if mask.mean() < NOTE_FRAC_MIN:
        return None
    H, W = mask.shape
    gy, gx = 40, 40
    ys = np.linspace(0, H, gy + 1).astype(int)
    xs = np.linspace(0, W, gx + 1).astype(int)
    pooled = np.zeros((gy, gx))
    for i in range(gy):
        for j in range(gx):
            block = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            pooled[i, j] = block.mean() if block.size else 0
    # 3x3 box smoothing so a compact note wins over a scattered yellow leaf
    pad = np.pad(pooled, 1, mode="edge")
    smooth = sum(pad[a:a + gy, b:b + gx] for a in range(3) for b in range(3)) / 9.0
    i, j = np.unravel_index(np.argmax(smooth), smooth.shape)
    if pooled[i, j] < CELL_PURITY_MIN:   # densest cell is not solid note
        return None
    win = mask[ys[max(i - 2, 0)]:ys[min(i + 3, gy)], xs[max(j - 2, 0)]:xs[min(j + 3, gx)]]
    yy, xx = np.nonzero(win)
    if yy.size == 0:
        return None
    y0 = ys[max(i - 2, 0)] + yy.min()
    y1 = ys[max(i - 2, 0)] + yy.max()
    x0 = xs[max(j - 2, 0)] + xx.min()
    x1 = xs[max(j - 2, 0)] + xx.max()
    if (y1 - y0) < 8 or (x1 - x0) < 8:
        return None
    return int(x0), int(y0), int(x1), int(y1)


def note_features(im: Image.Image, box) -> np.ndarray:
    # expand by 15 % so the crop keeps the whole word, not only the solid core
    x0, y0, x1, y1 = box
    dx, dy = int(0.15 * (x1 - x0)), int(0.15 * (y1 - y0))
    crop = im.crop((max(x0 - dx, 0), max(y0 - dy, 0),
                    min(x1 + dx, im.width), min(y1 + dy, im.height)))
    g = crop.convert("L").resize((40, 40), Image.BILINEAR)
    e = crop.convert("L").filter(ImageFilter.FIND_EDGES).resize((32, 32), Image.BILINEAR)
    return np.concatenate([np.asarray(g, dtype=np.float32).ravel() / 255.0,
                           np.asarray(e, dtype=np.float32).ravel() / 255.0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    meta = load_meta()
    if args.limit:
        meta = meta.groupby("label", observed=True, group_keys=False).head(
            max(1, args.limit // meta.label.nunique()))

    rows, feats, labels, ok = [], [], [], []
    for rec in meta.itertuples():
        path = IMG_ROOT.parent / rec.relative_path
        im = load_small(path)
        m = cream_mask(im)
        box = largest_blob_bbox(m)
        found = box is not None
        rows.append({
            "image_id": rec.image_id, "label": str(rec.label),
            "note_found": int(found),
            "note_frac": float(m.mean()),
            "x0": box[0] if found else np.nan, "y0": box[1] if found else np.nan,
            "x1": box[2] if found else np.nan, "y1": box[3] if found else np.nan,
            "w": im.width, "h": im.height,
        })
        if found:
            feats.append(note_features(im, box))
            labels.append(str(rec.label))
            ok.append(rec.image_id)

    nb = pd.DataFrame(rows)
    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    nb.to_csv(tdir / "note_boxes.csv", index=False)

    X, y = np.vstack(feats), np.array(labels)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, C=0.05, class_weight="balanced"))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    pred = np.empty_like(y)
    for tr, te in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    pd.DataFrame({"image_id": ok, "true": y, "pred": pred}).to_csv(
        tdir / "note_probe_preds.csv", index=False)
    acc = accuracy_score(y, pred)
    rec = recall_score(y, pred, average=None, labels=CLASS_ORDER, zero_division=0)
    per_class = pd.DataFrame({"class": [SHORT[c] for c in CLASS_ORDER], "note_only_recall": rec})
    per_class.round(3).to_csv(tdir / "note_probe_per_class.csv", index=False)

    by_dev = nb.groupby(nb.image_id.map(
        dict(zip(meta.image_id, meta.device_code)))).note_found.agg(["mean", "size"])
    md = [
        f"Note detected in **{nb.note_found.mean()*100:.1f}%** of {len(nb)} images "
        f"({nb.note_found.sum()}/{len(nb)}).\n",
        f"Note-only classifier (40x40 grey + 32x32 edges, 5-fold): "
        f"**accuracy {acc*100:.1f}%**, macro-recall {rec.mean()*100:.1f}% "
        f"(chance {100/len(set(y)):.1f}%).\n",
        md_table(by_dev.reset_index().rename(columns={"index": "device",
                                                      "mean": "detection_rate",
                                                      "size": "n"})),
        "",
        md_table(per_class.round(3)),
    ]
    (tdir / "note_probe.md").write_text("\n".join(md))
    print(f"note detected {nb.note_found.sum()}/{len(nb)} = {nb.note_found.mean()*100:.1f}%")
    print(by_dev.to_string())
    print(f"note-only accuracy {acc*100:.2f}% | chance {100/len(set(y)):.2f}%")
    print(per_class.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
