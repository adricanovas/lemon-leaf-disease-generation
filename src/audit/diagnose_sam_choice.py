#!/usr/bin/env python3
"""Diagnóstico: qué máscara elige SAM y por qué. Solo para depurar la selección.

Para N imágenes imprime todas las máscaras del generador automático con área, caja,
color medio, contacto con el borde y solape con el heurístico de color; además
prueba el modo "box prompt" con la caja del heurístico. Guarda recortes de control
en results/figures/sam_debug_<image_id>.png (imagen | máscara elegida | color).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from common import IMG_ROOT, OUT, ROOT, load_meta
from leaf_background_probe import leaf_mask, load_arrays
from leaf_mask_sam import CKPTS, CKPT_DIR, border_touch, pick


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--long", type=int, default=768)
    ap.add_argument("--ppside", type=int, default=16)
    args = ap.parse_args()

    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    cfg, ck = CKPTS["tiny"]
    model = build_sam2(cfg, str(CKPT_DIR / ck), device="cuda", apply_postprocessing=False)
    gen = SAM2AutomaticMaskGenerator(model, points_per_side=args.ppside,
                                     pred_iou_thresh=0.80, stability_score_thresh=0.90,
                                     box_nms_thresh=0.7, crop_n_layers=0, points_per_batch=64)
    predictor = SAM2ImagePredictor(model)

    meta = load_meta()
    nb = pd.read_csv(OUT / "tables" / "note_boxes.csv").set_index("image_id")
    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    for rec in meta.head(args.n).itertuples():
        a = load_arrays(IMG_ROOT.parent / rec.relative_path, args.long)
        H, W = a.shape[:2]
        colour = leaf_mask(a)
        b = nb.loc[rec.image_id]
        note_box = (int(b.x0), int(b.y0), int(b.x1), int(b.y1)) if bool(b.note_found) else None
        masks = gen.generate(a.astype(np.uint8))
        print(f"\n== {rec.image_id} {rec.label} {W}x{H} | máscaras={len(masks)} | "
              f"color frac={colour.mean():.3f}")
        rows = []
        for i, m in enumerate(sorted(masks, key=lambda x: -x["area"])[:8]):
            seg = m["segmentation"]
            rgb = a[seg].mean(0) if seg.any() else np.zeros(3)
            inter = (seg & colour).sum()
            rows.append({"i": i, "area_frac": round(float(seg.mean()), 3),
                         "R": round(float(rgb[0]), 0), "G": round(float(rgb[1]), 0),
                         "B": round(float(rgb[2]), 0),
                         "border": round(border_touch(seg), 2),
                         "iou_colour": round(float(inter / max(1, (seg | colour).sum())), 3),
                         "iou_pred": round(float(m.get("predicted_iou", 0)), 2),
                         "bbox": [int(v) for v in m["bbox"]]})
        print(pd.DataFrame(rows).to_string(index=False))
        # ordenado por croma (max-min de canal): la hoja es cromática, el papel no
        chrom = []
        for m in masks:
            seg = m["segmentation"]
            rgb = a[seg].mean(0)
            chrom.append((float(rgb.max() - rgb.min()), float(seg.mean()), rgb, seg))
        chrom.sort(key=lambda t: -t[0])
        print("   -- por croma --")
        for c, frac, rgb, seg in chrom[:6]:
            print(f"   croma {c:5.1f} area {frac:.3f} RGB {rgb.round(0)} "
                  f"border {border_touch(seg):.2f} "
                  f"iou_colour {(seg & colour).sum() / max(1, (seg | colour).sum()):.3f}")

        # box prompt con la caja del heurístico de color
        ys, xs = np.nonzero(colour)
        if len(ys) > 50:
            box = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
            predictor.set_image(a.astype(np.uint8))
            m3, sc, _ = predictor.predict(box=box[None, :], multimask_output=True)
            for j in range(m3.shape[0]):
                seg = m3[j] > 0.0
                print(f"   box-prompt {j}: area {seg.mean():.3f} score {float(sc[j]):.3f} "
                      f"iou_color {float((seg & colour).sum() / max(1, (seg | colour).sum())):.3f}")

        seg, info = pick(masks, note_box, a)
        chosen = seg if seg is not None else colour
        ov = a.copy()
        ov[chosen] = ov[chosen] * 0.4 + np.array([255, 0, 0]) * 0.6
        cview = a.copy()
        cview[colour] = cview[colour] * 0.4 + np.array([0, 255, 0]) * 0.6
        mont = np.concatenate([a, ov, cview], axis=1).astype(np.uint8)
        Image.fromarray(mont).save(figs / f"sam_debug_{rec.image_id}.png")
        print(f"   elegida: frac {chosen.mean():.3f} info {info}")


if __name__ == "__main__":
    main()
