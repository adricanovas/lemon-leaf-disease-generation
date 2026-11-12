#!/usr/bin/env python3
"""C1-c: how much of the label is decodable WITHOUT looking at the leaf.

Two families of "zero-pixel" predictors (no leaf pixel ever enters the model):

  A  metadata      campaign, device, orchard, sector  (4 categorical fields)
  B  image stats   mean_luminance, sharpness_lapvar, width, JPEG q_luma
                   (global statistics only, no spatial content)
  C  A + B

Each is evaluated twice:
  * random stratified 5-fold (the split the literature uses)
  * leave-one-campaign-out x5 (what survives a new campaign)

Reference points: chance = 1/11 = 9.1 %, majority class (Healthy) = 25.0 %.
A high score in A or C with a high LOCO score is the quantitative version of
H1: the tail classes are separable from acquisition attributes alone.

Usage: python src/audit/zero_pixel_probe.py
Writes results/tables/zero_pixel.csv and zero_pixel.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

from common import CLASS_ORDER, OUT, SHORT, load_meta, md_table

METADATA_FEATS = ["campaign", "device_code", "orchard_code", "sector"]
STAT_FEATS = ["mean_luminance", "sharpness_lapvar", "width", "q_luma"]
FEATS = {
    "A_metadata": METADATA_FEATS,
    "B_image_stats": STAT_FEATS,
    "C_metadata+stats": METADATA_FEATS + STAT_FEATS,
}
SEED = 42


def prep(meta: pd.DataFrame) -> pd.DataFrame:
    df = meta.copy()
    for c in METADATA_FEATS:
        df[c] = df[c].astype("category")
    return df


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, feats: list[str]):
    clf = HistGradientBoostingClassifier(
        categorical_features=[f for f in feats if f in METADATA_FEATS],
        max_iter=150, learning_rate=0.06, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=SEED,
    )
    clf.fit(train[feats], train["y"])
    return clf.predict(test[feats]), clf


def score(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "worst_class_recall": np.min(recall_score(
            y_true, y_pred, average=None, labels=sorted(set(y_true)),
            zero_division=0)) if len(set(y_true)) else np.nan,
    }


def main() -> None:
    meta = load_meta()
    dq = pd.read_csv(OUT / "tables" / "jpeg_quality.csv")
    meta = meta.merge(dq[["image_id", "q_luma"]], on="image_id")
    meta["y"] = meta["label"].astype(str)
    df = prep(meta)
    tdir = OUT / "tables"

    rows, per_class, pred_rows = [], [], []
    for name, feats in FEATS.items():
        for scheme in ("random5", "loco"):
            preds = pd.Series(index=df.index, dtype=object)
            if scheme == "random5":
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                for tr, te in skf.split(df, df.y):
                    p, _ = fit_predict(df.iloc[tr], df.iloc[te], feats)
                    preds.iloc[te] = p
            else:
                for camp in sorted(df.campaign.astype(str).unique()):
                    te = df.campaign.astype(str) == camp
                    tr = ~te
                    p, _ = fit_predict(df[tr], df[te], feats)
                    preds[te] = p
            s = score(df.y, preds.astype(str))
            s.update({"model": name, "scheme": scheme,
                      "unseen_labels": len(set(df.y) - set(preds.dropna().astype(str)))})
            rows.append(s)
            pred_rows.append(pd.DataFrame({
                "image_id": df.image_id.values, "model": name, "scheme": scheme,
                "true": df.y.values, "pred": preds.astype(str).values}))
            if scheme == "loco":
                rec = recall_score(df.y, preds.astype(str), average=None,
                                   labels=CLASS_ORDER, zero_division=0)
                for cls, r in zip(CLASS_ORDER, rec):
                    per_class.append({"model": name, "class": SHORT[cls], "loco_recall": r})
                # per-class recall on the random split too
                preds_r = preds.copy()
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                pr = pd.Series(index=df.index, dtype=object)
                for tr, te in skf.split(df, df.y):
                    p, _ = fit_predict(df.iloc[tr], df.iloc[te], feats)
                    pr.iloc[te] = p
                rec_r = recall_score(df.y, pr.astype(str), average=None,
                                     labels=CLASS_ORDER, zero_division=0)
                for cls, r in zip(CLASS_ORDER, rec_r):
                    per_class[-len(CLASS_ORDER) + CLASS_ORDER.index(cls)]["random5_recall"] = r

    pd.concat(pred_rows).to_csv(tdir / "zero_pixel_preds.csv", index=False)
    res = pd.DataFrame(rows)[["model", "scheme", "accuracy", "macro_f1",
                              "balanced_acc", "worst_class_recall"]]
    res.to_csv(tdir / "zero_pixel.csv", index=False)
    pc = pd.DataFrame(per_class)
    pc = pc.pivot(index="class", columns="model", values=["random5_recall", "loco_recall"])
    pc.columns = [f"{a}_{b}" for a, b in pc.columns]
    pc = pc.reindex([SHORT[c] for c in CLASS_ORDER])
    pc.round(3).to_csv(tdir / "zero_pixel_per_class.csv")

    md = ["Reference: chance 9.1 %, majority class 25.0 %.\n", md_table(res), "",
          "### Per-class recall (rows = true class)\n", md_table(pc.round(3).reset_index())]
    (tdir / "zero_pixel.md").write_text("\n".join(md))

    print("chance 0.091 | majority 0.250")
    print(res.round(4).to_string(index=False))
    print()
    print(pc.round(3).to_string())


if __name__ == "__main__":
    main()
