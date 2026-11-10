#!/usr/bin/env python3
"""C1-b: recover the JPEG quantisation table of every image and estimate quality.

The dataset README says nothing about compression, but the quantisation tables
are an acquisition attribute: if they differ systematically between devices (and
the device is confounded with the class), a classifier can estimate the label
from the compression level alone. This script parses the DQT segments directly
(no PIL, no re-encoding) and maps each luminance table to the nearest IJG quality
in 1..100 (Annex K scaling).

Usage: python src/audit/jpeg_dqt.py
Writes results/tables/jpeg_quality.csv and a per-device / per-class summary.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pandas as pd

from common import IMG_ROOT, OUT, SHORT, load_meta, md_table

STD_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]


def scaled_table(q: int) -> list[int]:
    q = min(max(q, 1), 100)
    scale = 5000 / q if q < 50 else 200 - 2 * q
    out = []
    for v in STD_LUMA:
        t = (v * scale + 50) // 100
        out.append(min(max(int(t), 1), 255))
    return out


def read_dqt(path: Path) -> list[list[int]]:
    """Return all 8-bit quantisation tables found before SOS."""
    tables: list[list[int]] = []
    with path.open("rb") as fh:
        if fh.read(2) != b"\xff\xd8":
            return tables
        while True:
            b = fh.read(1)
            if not b:
                break
            if b != b"\xff":
                continue
            marker = fh.read(1)
            while marker == b"\xff":
                marker = fh.read(1)
            if marker in (b"\xd9", b"\xda"):  # EOI / start of scan
                break
            (length,) = struct.unpack(">H", fh.read(2))
            payload = fh.read(length - 2)
            if marker == b"\xdb":  # DQT
                i = 0
                while i < len(payload):
                    pq, tq = payload[i] >> 4, payload[i] & 0x0F
                    i += 1
                    if pq == 0:
                        tables.append(list(payload[i:i + 64]))
                        i += 64
                    else:  # 16-bit table
                        tables.append(list(struct.unpack(">64H", payload[i:i + 128])))
                        i += 128
    return tables


def estimate_quality(table: list[int]) -> tuple[int, float]:
    best_q, best_err = 0, None
    for q in range(1, 101):
        err = sum((a - b) ** 2 for a, b in zip(table, scaled_table(q))) / 64
        if best_err is None or err < best_err:
            best_q, best_err = q, err
    return best_q, float(best_err)


def main() -> None:
    meta = load_meta()
    tdir = OUT / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rec in meta.itertuples():
        path = IMG_ROOT.parent / rec.relative_path
        tabs = read_dqt(path)
        if not tabs:
            rows.append({"image_id": rec.image_id, "q_luma": None, "q_chroma": None,
                         "dc_step": None, "mse_fit": None})
            continue
        q, err = estimate_quality(tabs[0])
        rows.append({
            "image_id": rec.image_id,
            "q_luma": q,
            "q_chroma": estimate_quality(tabs[1])[0] if len(tabs) > 1 else None,
            "dc_step": tabs[0][0],
            "mse_fit": round(err, 3),
        })
    dq = pd.DataFrame(rows)
    df = meta.merge(dq, on="image_id")
    df.to_csv(tdir / "jpeg_quality.csv", index=False)

    by_dev = (df.groupby("device_code")
                .agg(n=("image_id", "size"), q_luma=("q_luma", "median"),
                     q_min=("q_luma", "min"), q_max=("q_luma", "max"),
                     dc_step=("dc_step", "median")).reset_index())
    by_dev.to_csv(tdir / "jpeg_quality_by_device.csv", index=False)

    by_cls = (df.groupby("label", observed=True)
                .agg(n=("image_id", "size"), q_luma=("q_luma", "median"),
                     q_min=("q_luma", "min"), q_max=("q_luma", "max"),
                     devices=("device_code", lambda s: ",".join(sorted(s.unique()))))
                .reset_index())
    by_cls["label"] = [SHORT.get(str(c), str(c)) for c in by_cls["label"]]
    by_cls.to_csv(tdir / "jpeg_quality_by_class.csv", index=False)

    # is the quantisation table a deterministic function of the device?
    det = (df.groupby("device_code").q_luma.nunique())
    md = []
    md.append("### JPEG quantisation table by device\n")
    md.append(md_table(by_dev))
    md.append("\n### JPEG quality by class\n")
    md.append(md_table(by_cls))
    md.append("\n### Distinct luminance tables per device\n")
    md.append(md_table(det.reset_index(name="distinct_q").rename(columns={"index": "device"})))
    (tdir / "jpeg_quality.md").write_text("\n".join(md))

    print(by_dev.to_string(index=False))
    print()
    print(by_cls.to_string(index=False))
    print("\ndistinct q_luma per device:")
    print(det.to_string())
    print("\nclasses whose q_luma is unique to one device:",
          int((by_cls.devices.str.len() == 1).sum()), "/", len(by_cls))


if __name__ == "__main__":
    main()
