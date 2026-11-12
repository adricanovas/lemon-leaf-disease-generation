#!/usr/bin/env python3
"""Prepara el dataset de generación: recortes de hoja + captions con atributos.

Entrada: las 1.863 imágenes, la máscara SAM de hoja (`masks/leaf/<id>.png`, frame
de 768 px) y las cajas de la nota. Salida: `gen/data/<nombre>/{images,metadata.jsonl}`
en el formato que come diffusers (image + text), más `gen/data/<nombre>/stats.csv`.

Decisiones:
- se recorta la **caja de la hoja** con 12 % de margen y se cuadra; así la nota,
  que va arriba, queda fuera en la mayoría de los casos;
- las imágenes en que la nota entra >5 % en el recorte se marcan y se excluyen
  (no se puede generar una hoja creíble con una etiqueta manuscrita dentro);
- el caption lleva clase + síntoma + dispositivo + campaña + finca + sector: es la
  condición de atributos que el paper quiere poder muestrear;
- 1024 px de lado (SDXL) y PNG (sin doble compresión; la re-codificación JPEG se
  hace después con el codificador del dispositivo objetivo).

Uso: python src/gen/prepare_gen_dataset.py --name lld_cotonet --classes Cotonet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))
from common import IMG_ROOT, OUT, ROOT, load_meta  # noqa: E402

SYMPTOM = {
    "Healthy": "healthy green lemon leaf",
    "Thrips": "silvery feeding scars and curled leaf edges",
    "RedMite": "fine stippling and reddish mites on the leaf",
    "Cotonet": "white cottony mealybug colonies on the leaf",
    "Aphid": "aphid colonies and sticky honeydew on the leaf",
    "MagnesiumDeficiency": "interveinal chlorosis with green veins",
    "IronDeficiency": "pale yellow leaf with green veins",
    "LeafMiner": "serpentine mines inside the leaf blade",
    "NitrogenDeficiency": "uniform pale green to yellow leaf",
    "ManganeseDeficiency": "mottled chlorosis with green veins",
    "ZincDeficiency": "small mottled leaf with short internodes",
}
DEVICE_NAME = {"C": "Sony RX100 VII compact camera", "M": "Google Pixel 9 phone camera"}


def loaded(path: Path, long_side: int) -> Image.Image:
    im = Image.open(path)
    im.draft("RGB", (long_side, long_side))
    if max(im.size) > long_side:
        s = long_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR)
    return im.convert("RGB")


def square_crop(im: Image.Image, box, margin: float, size: int) -> tuple[Image.Image, tuple]:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    dx, dy = int(margin * w), int(margin * h)
    x0, y0, x1, y1 = max(0, x0 - dx), max(0, y0 - dy), min(im.width, x1 + dx), min(im.height, y1 + dy)
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    l, t = cx - side // 2, cy - side // 2
    crop = Image.new("RGB", (side, side), (255, 255, 255))
    crop.paste(im.crop((max(0, l), max(0, t), min(im.width, l + side), min(im.height, t + side))),
               (max(0, -l), max(0, -t)))
    return crop.resize((size, size), Image.LANCZOS), (l, t, l + side, t + side)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lld_all")
    ap.add_argument("--classes", nargs="*", default=[])
    ap.add_argument("--long", type=int, default=768, help="frame de la máscara y de las cajas")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--margin", type=float, default=0.12)
    ap.add_argument("--note-tol", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode", default="crop", choices=["crop", "frame"],
                    help="crop = recorte de la hoja; frame = encuadre completo (centro cuadrado), nota tapada")
    args = ap.parse_args()

    meta = load_meta()
    if args.classes:
        meta = meta[meta.label.astype(str).isin(args.classes)]
    if args.limit:
        meta = meta.head(args.limit)
    masks = ROOT / "masks" / "leaf"
    boxes = pd.read_csv(OUT / "tables" / "note_boxes.csv").set_index("image_id")

    outdir = ROOT / "gen" / "data" / args.name
    (outdir / "images").mkdir(parents=True, exist_ok=True)
    jsonl, rows = [], []
    skipped = {"no_mask": 0, "empty_mask": 0, "note_inside": 0}
    for rec in meta.itertuples():
        mp = masks / f"{rec.image_id}.png"
        if not mp.exists():
            skipped["no_mask"] += 1
            continue
        m = np.asarray(Image.open(mp).convert("L")) > 127
        if m.sum() < 50:
            skipped["empty_mask"] += 1
            continue
        im = loaded(IMG_ROOT.parent / rec.relative_path, args.long)
        if args.mode == "frame":
            # encuadre completo: centro cuadrado, y la nota tapada en blanco
            side = min(im.size)
            l, t = (im.width - side) // 2, (im.height - side) // 2
            crop = im.crop((l, t, l + side, t + side)).resize((args.size, args.size), Image.LANCZOS)
            cbox = (l, t, l + side, t + side)
        else:
            ys, xs = np.nonzero(m)
            box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            crop, cbox = square_crop(im, box, args.margin, args.size)

        note_frac = 0.0
        b = boxes.loc[rec.image_id] if rec.image_id in boxes.index else None
        if b is not None and bool(b.note_found):
            ix = max(0, min(cbox[2], int(b.x1)) - max(cbox[0], int(b.x0)))
            iy = max(0, min(cbox[3], int(b.y1)) - max(cbox[1], int(b.y0)))
            note_frac = ix * iy / max(1, (cbox[2] - cbox[0]) * (cbox[3] - cbox[1]))
        if args.mode == "frame":
            # en el encuadre completo la nota no se descarta: se tapa
            if b is not None and bool(b.note_found) and note_frac > 0:
                sc = args.size / args.long
                from PIL import ImageDraw
                d = ImageDraw.Draw(crop)
                pad = 4
                d.rectangle([int((b.x0 - cbox[0]) * sc) - pad, int((b.y0 - cbox[1]) * sc) - pad,
                             int((b.x1 - cbox[0]) * sc) + pad, int((b.y1 - cbox[1]) * sc) + pad],
                            fill=(255, 255, 255))
        elif note_frac > args.note_tol:
            skipped["note_inside"] += 1
            continue

        dev = str(rec.device_code)
        cap = (f"a macro photograph of a lemon leaf with {SYMPTOM.get(str(rec.label), str(rec.label))}, "
               f"shot with a {DEVICE_NAME.get(dev, 'camera')}, campaign {rec.campaign}, "
               f"orchard {rec.orchard_code} sector {rec.sector}")
        fn = f"{rec.image_id}.png"
        crop.save(outdir / "images" / fn)
        jsonl.append({"file_name": f"images/{fn}", "text": cap})
        rows.append({"image_id": rec.image_id, "label": str(rec.label), "file_name": fn,
                     "campaign": str(rec.campaign), "device_code": dev,
                     "orchard": str(rec.orchard_code), "sector": str(rec.sector),
                     "leaf_frac_mask": float(m.mean()), "note_frac_crop": round(note_frac, 4)})

    with (outdir / "metadata.jsonl").open("w") as f:
        for r in jsonl:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "stats.csv", index=False)
    print(f"{len(df)} recortes -> {outdir}  | saltados: {skipped}")
    if len(df):
        print(df.groupby("label").size().to_string())
        print("nota dentro del recorte >5 %%: %d" % skipped["note_inside"])
        # rejilla de control 4x4
        k = min(16, len(df))
        idx = np.linspace(0, len(df) - 1, k).astype(int)
        tile = args.size // 4
        grid = Image.new("RGB", (4 * tile, ((k + 3) // 4) * tile), "white")
        for j, i in enumerate(idx):
            im = Image.open(outdir / "images" / df.file_name.iloc[i]).resize((tile, tile), Image.BILINEAR)
            grid.paste(im, ((j % 4) * tile, (j // 4) * tile))
        (OUT / "figures").mkdir(parents=True, exist_ok=True)
        grid.save(OUT / "figures" / f"gen_samples_{args.name}.png")
        print("rejilla:", OUT / "figures" / f"gen_samples_{args.name}.png")


if __name__ == "__main__":
    main()
