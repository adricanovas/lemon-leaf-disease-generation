#!/usr/bin/env python3
"""C1-a: coverage and confound audit of LLD from metadata alone.

Computes, per class:
  * n and share of the dataset;
  * normalised entropy of the class over campaign / device / orchard / sector
    (0 = the class exists in a single level, 1 = spread evenly);
  * the support set S(c) = {(campaign, device, orchard, sector)} it covers and
    the coverage ratio |S(c)| / |S_all|, where S_all is every cell observed in
    the dataset (so coverage is relative to what the collection actually
    reached, not to a theoretical grid);
  * the share of its images that fall in cells with n_cell < 5 (a cell too
    small to train or validate anything on).

Also dumps the class x attribute crosstabs and a "perfect confusion" table.

Usage: python src/audit/coverage.py
Writes results/tables/coverage.csv, crosstab_*.csv and coverage.md
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import (ATTRS, CLASS_ORDER, OUT, SHORT, load_meta, entropy,
                    md_table)

CELL = ["campaign", "device_code", "orchard_code", "sector"]
MIN_CELL = 5


def main() -> None:
    meta = load_meta()
    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)

    all_cells = meta.groupby(CELL, observed=True).size()
    n_cells = len(all_cells)
    cells_small = set(all_cells[all_cells < MIN_CELL].index)

    rows = []
    for cls in CLASS_ORDER:
        sub = meta[meta.label == cls]
        cells = sub.groupby(CELL, observed=True).size()
        coverage = len(cells) / n_cells
        in_small = sum(c for key, c in cells.items() if key in cells_small)
        rows.append({
            "class": SHORT[cls],
            "n": len(sub),
            "share_%": 100 * len(sub) / len(meta),
            "H_campaign": entropy(sub.campaign.value_counts().reindex(
                sorted(meta.campaign.unique()), fill_value=0), k=meta.campaign.nunique()),
            "H_device": entropy(sub.device_code.value_counts().reindex(
                sorted(meta.device_code.unique()), fill_value=0), k=meta.device_code.nunique()),
            "H_orchard": entropy(sub.orchard_code.value_counts().reindex(
                sorted(meta.orchard_code.unique()), fill_value=0), k=meta.orchard_code.nunique()),
            "H_sector": entropy(sub.sector.value_counts().reindex(
                sorted(meta.sector.unique()), fill_value=0), k=meta.sector.nunique()),
            "cells": len(cells),
            "cells_total": n_cells,
            "coverage_%": 100 * coverage,
            "img_in_cell_lt5_%": 100 * in_small / len(sub) if len(sub) else 0.0,
        })
    cov = pd.DataFrame(rows)
    cov.to_csv(tdir / "coverage.csv", index=False)
    (tdir / "coverage.md").write_text(md_table(cov))

    # crosstabs: class x attribute, counts
    for attr in ATTRS:
        ct = pd.crosstab(meta.label, meta[attr]).reindex(CLASS_ORDER).fillna(0).astype(int)
        ct.index = [SHORT[c] for c in ct.index]
        ct.to_csv(tdir / f"crosstab_{attr}.csv")
        (tdir / f"crosstab_{attr}.md").write_text(md_table(
            ct.reset_index().rename(columns={"index": "class"})))

    # perfect / near-perfect confusion: classes where one level holds >=90 % of images
    conf_rows = []
    for cls in CLASS_ORDER:
        sub = meta[meta.label == cls]
        if not len(sub):
            continue
        row = {"class": SHORT[cls], "n": len(sub)}
        worst = 0.0
        for attr in ATTRS:
            vc = sub[attr].value_counts()
            top, frac = vc.index[0], vc.iloc[0] / len(sub)
            row[attr] = f"{top} ({100*frac:.0f}%)"
            worst = max(worst, frac)
        row["max_single_level_%"] = 100 * worst
        conf_rows.append(row)
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(tdir / "confusion_summary.csv", index=False)
    (tdir / "confusion_summary.md").write_text(md_table(conf))

    # how much of the dataset sits in cells that are label-pure
    cell_label = meta.groupby(CELL + ["label"], observed=True).size().reset_index(name="n")
    purity = cell_label.groupby(CELL, observed=True).apply(
        lambda d: d.n.max() / d.n.sum(), include_groups=False)
    impure_cells = (purity < 1.0).sum()

    print(f"cells (campaign x device x orchard x sector) observed: {n_cells}")
    print(f"cells with n < {MIN_CELL}: {len(cells_small)} "
          f"({100*len(cells_small)/n_cells:.1f}% of cells, "
          f"{100*sum(all_cells[c] for c in cells_small)/len(meta):.1f}% of images)")
    print(f"cells containing more than one class: {impure_cells}")
    print()
    print(cov.to_string(index=False))
    print()
    print(conf.to_string(index=False))


if __name__ == "__main__":
    main()
