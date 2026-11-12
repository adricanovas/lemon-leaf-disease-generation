#!/usr/bin/env python3
"""Sintético con FONDO REAL y hoja generada: inpainting sobre la región de la hoja.

Es la versión que el informe deja como siguiente paso: en lugar de generar escenas
enteras (el LoRA inventa también el fondo), se toma un fondo real de otra campaña, se
borra su hoja y se le pide al modelo de inpainting una hoja de la clase objetivo. Así el
sintético aporta lo único que no se puede copiar —la hoja de la clase— y hereda del real
el escenario, que es justo lo que el clasificador usa (Tabla 5).

Uso: python src/gen/make_inpaint.py --n 448 --out gen/samples/inpaint_cotonet/png \
        --lora gen/lora/frames_cotonet/final --exclude-campaign C5
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "audit"))
from common import ROOT, load_meta  # noqa: E402
from prepare_gen_dataset import SYMPTOM, DEVICE_NAME, loaded  # noqa: E402
from note_mask_util import note_mask  # noqa: E402


def leaf_mask_on(path_img: Image.Image, image_id: str, size: int, dilate: int = 12):
    """Máscara SAM de la hoja de `image_id`, llevada al encuadre centro-cuadrado."""
    mp = ROOT / "masks" / "leaf" / f"{image_id}.png"
    if not mp.exists():
        return None
    w, h = path_img.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    m = Image.open(mp).convert("L").resize((w, h), Image.NEAREST).crop((l, t, l + s, t + s))
    m = m.resize((size, size), Image.NEAREST).filter(ImageFilter.MaxFilter(2 * dilate + 1))
    return np.asarray(m) > 127


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "models" / "sdxl_inpaint"))
    ap.add_argument("--lora", default="")
    ap.add_argument("--target", default="Cotonet")
    ap.add_argument("--n", type=int, default=448)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-campaign", default="C5")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import StableDiffusionXLInpaintPipeline

    dev = "cuda"
    pipe = StableDiffusionXLInpaintPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                            use_safetensors=True)
    if args.lora:
        # antes: try/except que seguía sin LoRA y sólo avisaba; ahora falla (lora_util.py)
        from lora_util import load_unet_lora
        load_unet_lora(pipe, ROOT / args.lora)
    pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)

    meta = load_meta()
    donors = meta[meta.campaign.astype(str) != args.exclude_campaign]
    rnd = random.Random(args.seed)
    outdir = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    rows, done, t0 = [], 0, time.time()
    tried = 0
    while done < args.n and tried < args.n * 3:
        tried += 1
        d = donors.iloc[rnd.randrange(len(donors))]
        img = loaded(ROOT / "Lemon" / d.relative_path, args.size)
        w, h = img.size
        s = min(w, h)
        l, t = (w - s) // 2, (h - s) // 2
        img = img.crop((l, t, l + s, t + s)).resize((args.size, args.size), Image.LANCZOS)
        lm = leaf_mask_on(loaded(ROOT / "Lemon" / d.relative_path, args.size), d.image_id, args.size)
        if lm is None or lm.mean() < 0.005:
            continue
        a = np.asarray(img).copy()
        bg_mean = a[~lm].mean(0)
        a[lm] = bg_mean                      # borra la hoja: sólo queda el escenario
        erased = Image.fromarray(a)
        mask_img = Image.fromarray((lm * 255).astype(np.uint8))
        dev_name = DEVICE_NAME.get(str(d.device_code), "camera")
        prompt = (f"a macro photograph of a lemon leaf with "
                  f"{SYMPTOM.get(args.target, args.target)}, shot with a {dev_name}, "
                  f"campaign {d.campaign}, orchard {d.orchard_code} sector {d.sector}")
        g = torch.Generator(device=dev).manual_seed(args.seed + tried)
        out = pipe(prompt=prompt, image=erased, mask_image=mask_img,
                   num_inference_steps=args.steps, guidance_scale=args.guidance,
                   width=args.size, height=args.size, generator=g).images[0]
        # la nota del donante se tapa DESPUÉS del inpainting (si no, el modelo la repinta)
        if d.image_id in meta.set_index("image_id").index:
            from common import OUT as OUTD
            nb = ROOT / "results" / "tables" / "note_boxes.csv"
            if nb.exists():
                import pandas as pd
                boxes = pd.read_csv(nb).set_index("image_id")
                if d.image_id in boxes.index and bool(boxes.loc[d.image_id].note_found):
                    b = boxes.loc[d.image_id]
                    whole = loaded(ROOT / "Lemon" / d.relative_path, args.size)
                    nm = note_mask(np.asarray(whole), (b.x0, b.y0, b.x1, b.y1), 768)[t:t + s, l:l + s]
                    nm_img = Image.fromarray((nm * 255).astype(np.uint8)).resize(
                        (args.size, args.size), Image.NEAREST)
                    a2 = np.asarray(out).copy()
                    a2[np.asarray(nm_img) > 127] = 255
                    out = Image.fromarray(a2)
        fn = f"ip_{done:04d}.png"
        out.save(outdir / fn)
        rows.append({"file_name": fn, "donor": d.image_id, "campaign": str(d.campaign),
                     "device": str(d.device_code), "prompt": prompt})
        done += 1
        if done % 25 == 0:
            el = time.time() - t0
            print(f"  {done}/{args.n}  {el / done:.2f} s/imagen  "
                  f"eta {el / done * (args.n - done) / 60:.1f} min", flush=True)

    import pandas as pd
    pd.DataFrame(rows).to_csv(outdir.parent / "inpaint.csv", index=False)
    print(f"{len(rows)} imágenes -> {outdir}")


if __name__ == "__main__":
    main()
