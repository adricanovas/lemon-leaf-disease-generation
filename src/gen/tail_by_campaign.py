#!/usr/bin/env python3
"""Tail classes (leaf miner, aphid) per held-out campaign: recall, precision and false alarms.

Input:  results/preds_tail/preds_tail_<arm>_<class>_<campaign>_f<fold>_r<dose>_s<seed>.csv
        (columns true, pred; written by jobs/array_tail_preds.sbatch)
Output: results/tables/tail_by_campaign.csv and .md

r=0 is the real-only model. False alarms are the fraction of the test images of the other classes
that are predicted as the target class. Donor leaves and backgrounds of the copy-paste arm exclude
the held-out campaign. Values are means over seeds, in %.

Usage: python src/gen/tail_by_campaign.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PREDS = ROOT / "results" / "preds_tail"
OUT = ROOT / "results" / "tables"
NAME = re.compile(r"preds_tail_(\w+?)_(LeafMiner|Aphid)_(C\d)_f\d_r([\d.]+)_s(\d+)$")


def main() -> None:
    rows = []
    for f in sorted(PREDS.glob("preds_tail_*.csv")):
        m = NAME.match(f.stem)
        if not m:
            continue
        arm, cls, camp, r, seed = m.groups()
        d = pd.read_csv(f)
        is_t, says_t = d.true == cls, d.pred == cls
        rows.append({
            "class": cls, "arm": "real only" if float(r) == 0 else arm, "test": camp,
            "seed": int(seed), "n": int(is_t.sum()),
            "recall": 100 * says_t[is_t].mean(),
            # undefined when the class is never predicted: left out of the mean
            "precision": 100 * is_t[says_t].mean() if says_t.any() else float("nan"),
            "false_alarms": 100 * says_t[~is_t].mean(),
            "accuracy": 100 * (d.true == d.pred).mean(),
        })
    if not rows:
        raise SystemExit(f"no predictions in {PREDS}")
    df = pd.DataFrame(rows)
    metrics = ["recall", "precision", "false_alarms", "accuracy"]
    g = df.groupby(["class", "arm", "test"])
    t = g[metrics].mean()
    t.insert(0, "n", g.n.first())
    t.insert(1, "seeds", g.size())
    for c in metrics[:3]:
        t[f"{c}_sd"] = g[c].std()
    t = t.round(1).reset_index()
    t.to_csv(OUT / "tail_by_campaign.csv", index=False)
    mean = g[metrics].mean().groupby(["class", "arm"]).mean().round(1).reset_index()

    def md(x: pd.DataFrame) -> list[str]:
        return ["| " + " | ".join(x.columns) + " |", "|" + " --- |" * x.shape[1],
                *("| " + " | ".join(map(str, v)) + " |" for v in x.itertuples(index=False))]

    lines = ["# Tail classes per held-out campaign (%, mean over seeds)", "", *md(t), "",
             "## Mean over held-out campaigns", "", *md(mean)]
    (OUT / "tail_by_campaign.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
