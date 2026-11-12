#!/usr/bin/env python3
"""Máscara de hoja con SAM 2 (reemplaza el heurístico de color de C1-e).

Motivo: la regla de color falla justo donde importa (hoja con lesión parda o
clorótica), y eso mete píxeles de lesión en el "fondo" del test hoja/fondo e
infla el resultado. SAM delimita el objeto sin mirar el color.

Selección de la máscara, sin usar color:
  1. descarta las máscaras que se solapan >50 % con la caja de la nota,
  2. descarta las que tocan el borde de la imagen (el papel y la cuadrícula lo
     tocan; la hoja, normalmente no),
  3. de las que quedan, la de mayor área con fracción en [0.005, 0.85],
  4. si no queda ninguna, fallback al heurístico de color (queda marcado en el
     CSV y en el log).

Uso: python src/audit/leaf_mask_sam.py [--long 1024] [--ppside 16] [--limit N]
Salida: masks/leaf/<image_id>.png (255 = hoja) + results/tables/leaf_mask_sam.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import IMG_ROOT, OUT, ROOT, load_meta
from leaf_background_probe import leaf_mask, load_arrays  # mismo frame y heurístico

CKPTS = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
}
CKPT_DIR = Path.home() / "models" / "sam2"


def border_touch(mask: np.ndarray) -> float:
    """Fracción del contorno de la imagen que la máscara ocupa."""
    b = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float(b.mean())


CHROMA_MIN = 25.0      # un objeto cromático (hoja verde ~70-86); papel y sombra <11
BG_AREA_MAX = 0.85
BORDER_MAX = 0.10


def is_cream(rgb: np.ndarray) -> bool:
    """Nota manuscrita / papel amarillento: brillante, R≈G, B claramente menor."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    return r > 195 and g > 190 and b < 185 and (r - b) > 40


def pick(masks, note_box, a: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Elige la máscara de la HOJA entre las de SAM, sin umbrales de verde.

    Descarta (a) lo que se solapa con la nota, (b) lo que es crema o brillante
    (nota, papel), (c) lo que no es cromático (fondo gris, cuadrícula, sombra),
    (d) lo que toca el borde (el papel lo toca). De lo que queda, la mayor área.
    """
    H, W = a.shape[:2]
    info = {"n_masks": len(masks), "reason": "sin candidatas"}
    cands = []
    for m in masks:
        seg = m["segmentation"]
        frac = float(seg.mean())
        if not (0.0005 <= frac <= BG_AREA_MAX) or not seg.any():
            continue
        rgb = a[seg].mean(0)
        chroma = float(rgb.max() - rgb.min())
        if chroma < CHROMA_MIN or is_cream(rgb):
            continue
        if note_box is not None:
            x0, y0, x1, y1 = note_box
            box_area = max(1, (x1 - x0) * (y1 - y0))
            if seg[max(y0, 0):y1, max(x0, 0):x1].sum() / box_area > 0.4:
                continue
        if border_touch(seg) > BORDER_MAX:
            continue
        cands.append((frac, chroma, m.get("predicted_iou", 0.0), seg))
    if not cands:
        return None, info
    cands.sort(key=lambda t: t[0], reverse=True)
    frac, chroma, piou, seg = cands[0]
    info.update({"reason": "sam", "frac": frac, "chroma": chroma,
                 "pred_iou": piou, "n_cand": len(cands)})
    return seg, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", type=int, default=768,
                    help="lado largo; 768 es el frame de note_boxes.csv")
    ap.add_argument("--ppside", type=int, default=16, help="puntos por lado del generador automático")
    ap.add_argument("--size", default="tiny", choices=list(CKPTS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--iou-thresh", type=float, default=0.80)
    ap.add_argument("--stab-thresh", type=float, default=0.90)
    args = ap.parse_args()

    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    cfg_name, ckpt_name = CKPTS[args.size]
    ckpt = CKPT_DIR / ckpt_name
    if not ckpt.exists():
        raise SystemExit(f"falta el checkpoint {ckpt}: descárgalo de dl.fbaipublicfiles.com")
    print("GPU:", torch.cuda.get_device_name(0), "| ckpt:", ckpt, flush=True)
    model = build_sam2(cfg_name, str(ckpt), device="cuda", apply_postprocessing=False)
    gen = SAM2AutomaticMaskGenerator(
        model, points_per_side=args.ppside, pred_iou_thresh=args.iou_thresh,
        stability_score_thresh=args.stab_thresh, box_nms_thresh=0.7,
        crop_n_layers=0, points_per_batch=64,
    )

    meta = load_meta()
    if args.limit:
        meta = meta.head(args.limit)
    boxes = OUT / "tables" / "note_boxes.csv"
    nb = pd.read_csv(boxes).set_index("image_id") if boxes.exists() else None

    outdir = ROOT / "masks" / "leaf"
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for i, rec in enumerate(meta.itertuples(), 1):
        path = IMG_ROOT.parent / rec.relative_path
        a = load_arrays(path, args.long)                     # float32 HxWx3, frame del probe
        note_box = None
        if nb is not None and rec.image_id in nb.index:
            b = nb.loc[rec.image_id]
            if bool(b.note_found):
                note_box = (int(b.x0), int(b.y0), int(b.x1), int(b.y1))
        masks = gen.generate(a.astype(np.uint8))
        seg, info = pick(masks, note_box, a)
        colour = leaf_mask(a)
        fallback = seg is None
        if fallback:
            seg = colour
        iou = float((seg & colour).sum() / max(1, (seg | colour).sum()))
        Image.fromarray((seg * 255).astype(np.uint8)).save(outdir / f"{rec.image_id}.png")
        rows.append({"image_id": rec.image_id, "label": str(rec.label),
                     "n_masks": info.get("n_masks", 0),
                     "n_cand": info.get("n_cand", 0),
                     "reason": info.get("reason", ""),
                     "chroma": info.get("chroma", np.nan),
                     "leaf_frac_sam": float(seg.mean()),
                     "leaf_frac_colour": float(colour.mean()),
                     "iou_with_colour": iou,
                     "fallback": int(fallback),
                     "w": a.shape[1], "h": a.shape[0]})
        if i % 25 == 0 or i == len(meta):
            el = time.time() - t0
            print(f"  {i}/{len(meta)}  {el / i:.2f} s/imagen  "
                  f"eta {el / i * (len(meta) - i) / 60:.1f} min  "
                  f"fallback {sum(r['fallback'] for r in rows)}", flush=True)

    df = pd.DataFrame(rows)
    tdir = OUT / "tables"
    df.to_csv(tdir / "leaf_mask_sam.csv", index=False)
    print(df[["leaf_frac_sam", "leaf_frac_colour", "iou_with_colour", "fallback"]]
          .describe().round(3).to_string())
    print(f"fallback: {df.fallback.sum()}/{len(df)} ({df.fallback.mean() * 100:.1f} %)")


if __name__ == "__main__":
    main()
