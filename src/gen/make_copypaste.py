#!/usr/bin/env python3
"""Baseline NO generativo: copiar-pegar hojas de una clase sobre fondos de otra campaña.

Es el contrafactual clásico del sintético: si copiar-pegar mejora tanto como el difusión,
el generador no aporta; si no mejora, el problema es la cobertura, no el realismo.

Procedimiento, por imagen:
  1. coge un recorte real de la clase objetivo (con su máscara SAM de hoja),
  2. coge un fondo donante de una campaña que NO sea la de test (por defecto C5),
  3. escala la hoja a un tamaño aleatorio (0,35-0,75 del lado), la coloca en una posición
     aleatoria del tercio central y le aplica jitter de brillo/color suave,
  4. compone con la máscara y guarda PNG 1024.

Uso: python src/gen/make_copypaste.py --classes Cotonet --n 448 \
        --out gen/samples/copypaste_cotonet/png --exclude-campaign C5
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "audit"))
from common import ROOT, load_meta  # noqa: E402
from note_mask_util import note_mask  # noqa: E402
from prepare_gen_dataset import square_crop, loaded  # noqa: E402

SIZE = 1024


def masked_crop(image_id: str, size: int) -> tuple[Image.Image, np.ndarray] | None:
    """Recorte de la hoja con la misma geometría que prepare_gen_dataset + su máscara."""
    mp = ROOT / "masks" / "leaf" / f"{image_id}.png"
    meta = load_meta().set_index("image_id")
    if image_id not in meta.index or not mp.exists():
        return None
    rec = meta.loc[image_id]
    m = np.asarray(Image.open(mp).convert("L")) > 127
    if m.sum() < 50:
        return None
    ys, xs = np.nonzero(m)
    im = loaded(ROOT / "Lemon" / rec.relative_path, 768)
    crop, cbox = square_crop(im, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), 0.12, size)
    mc = Image.fromarray((m * 255).astype(np.uint8)).resize(im.size, Image.NEAREST)
    mc, _ = square_crop(mc.convert("RGB"), (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())), 0.12, size)
    return crop, (np.asarray(mc.convert("L")) > 127)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="*", default=["Cotonet"])
    ap.add_argument("--n", type=int, default=448)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-campaign", default="C5")
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--strict", action="store_true",
                    help="las HOJAS donantes también excluyen la campaña de test (sin fuga). "
                         "Obligatorio en clases presentes en varias campañas; imposible en "
                         "Cotonet, que sólo existe en C5.")
    ap.add_argument("--leaf-campaign", default="",
                    help="restringe las HOJAS donantes a esta campaña. Control de montaje "
                         "de clase equivocada: --classes Thrips --leaf-campaign C5 genera el "
                         "mismo collage que el de Cotonet (hojas de C5 sobre fondos C1-C4) "
                         "pero con hojas de otra clase; se evalúa etiquetado como Cotonet.")
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    np.random.seed(args.seed)
    meta = load_meta()
    target = meta[meta.label.astype(str).isin(args.classes)]
    if args.strict:
        target = target[target.campaign.astype(str) != args.exclude_campaign]
    if args.leaf_campaign:
        target = target[target.campaign.astype(str) == args.leaf_campaign]
    if not len(target):
        raise SystemExit(f"sin hojas de {args.classes} fuera de {args.exclude_campaign}: "
                         "este fold no admite copiar-pegar sin fuga")
    donors = meta[meta.campaign.astype(str) != args.exclude_campaign]
    boxes = pd.read_csv(ROOT / "results" / "tables" / "note_boxes.csv").set_index("image_id")
    outdir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"objetivo: {len(target)} imágenes (strict={args.strict}) | "
          f"donantes de fondo: {len(donors)} (sin {args.exclude_campaign})", flush=True)

    rows = []
    for i in range(args.n):
        rec = target.iloc[rnd.randrange(len(target))]
        got = masked_crop(rec.image_id, args.size)
        if got is None:
            continue
        leaf, mask = got
        drec = donors.iloc[rnd.randrange(len(donors))]
        bg = loaded(ROOT / "Lemon" / drec.relative_path, args.size)
        w, h = bg.size
        s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        bg = bg.crop((l, t, l + s, t + s)).resize((args.size, args.size), Image.LANCZOS)
        # tapar la nota del DONANTE: si no, el collage hereda una etiqueta manuscrita
        # que además dice otra clase (fuga y contradicción a la vez)
        if drec.image_id in boxes.index and bool(boxes.loc[drec.image_id].note_found):
            b = boxes.loc[drec.image_id]
            # la caja subestima la nota: se usa caja crecida ∩ crema (ver note_mask_util)
            whole = loaded(ROOT / "Lemon" / drec.relative_path, args.size)
            m = note_mask(np.asarray(whole), (b.x0, b.y0, b.x1, b.y1), 768)
            m = m[t:t + s, l:l + s]
            mimg = Image.fromarray((m * 255).astype(np.uint8)).resize((args.size, args.size), Image.NEAREST)
            a_bg = np.asarray(bg).copy()
            a_bg[np.asarray(mimg) > 127] = 255
            bg = Image.fromarray(a_bg)

        # escala la hoja y la coloca en el tercio central
        side = int(args.size * rnd.uniform(0.35, 0.75))
        leaf_r = leaf.resize((side, side), Image.LANCZOS)
        mask_r = Image.fromarray((mask * 255).astype(np.uint8)).resize((side, side), Image.NEAREST)
        # jitter de brillo y color
        a = np.asarray(leaf_r, np.float32)
        a *= np.array([rnd.uniform(0.92, 1.08), rnd.uniform(0.95, 1.05), rnd.uniform(0.92, 1.08)], np.float32)
        leaf_j = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        x = rnd.randrange(args.size // 6, max(args.size // 6 + 1, args.size * 5 // 6 - side))
        y = rnd.randrange(args.size // 6, max(args.size // 6 + 1, args.size * 5 // 6 - side))
        bg.paste(leaf_j, (x, y), mask_r)
        fn = f"cp_{i:04d}.png"
        bg.save(outdir / fn)
        rows.append({"file_name": fn, "source": rec.image_id, "donor": drec.image_id,
                     "x": x, "y": y, "side": side})
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{args.n}", flush=True)

    pd.DataFrame(rows).to_csv(outdir.parent / "copypaste.csv", index=False)
    print(f"{len(rows)} imágenes -> {outdir}")


if __name__ == "__main__":
    main()
