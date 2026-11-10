"""Shared helpers for the LLD confound audit."""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "Lemon"
META_CSV = DATASET / "metadata.csv"
IMG_ROOT = DATASET / "images"
OUT = ROOT / "results"

# Acquisition attributes, in the order they appear in every table.
ATTRS = ["campaign", "device_code", "orchard_code", "sector"]

CLASS_ORDER = [
    "Healthy", "Thrips", "RedMite", "Cotonet", "Aphid", "MagnesiumDeficiency",
    "IronDeficiency", "LeafMiner", "NitrogenDeficiency", "ManganeseDeficiency",
    "ZincDeficiency",
]
SHORT = {
    "Healthy": "Healthy", "Thrips": "Thrips", "RedMite": "RedMite",
    "Cotonet": "Cotonet", "Aphid": "Aphid", "MagnesiumDeficiency": "Mg",
    "IronDeficiency": "Fe", "LeafMiner": "LeafMiner",
    "NitrogenDeficiency": "N", "ManganeseDeficiency": "Mn",
    "ZincDeficiency": "Zn",
}


def load_meta() -> pd.DataFrame:
    meta = pd.read_csv(META_CSV)
    meta["label"] = pd.Categorical(meta["label"], categories=CLASS_ORDER, ordered=True)
    return meta


def entropy(counts, k: int) -> float:
    """Shannon entropy in nats normalised by log(k), k = number of possible levels.

    k is passed explicitly so a class confined to one level scores 0 and a class
    spread uniformly over all k levels scores 1, independently of n.
    """
    counts = [c for c in counts if c > 0]
    n = sum(counts)
    if n == 0 or k <= 1:
        return 0.0
    h = -sum((c / n) * math.log(c / n) for c in counts)
    return h / math.log(k)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Minimal markdown table writer (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join(":---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
