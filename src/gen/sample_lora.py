#!/usr/bin/env python3
"""Muestrea el LoRA de SDXL y escribe PNG + JPEG re-codificado (plan §5.6 L0).

El sintético se guarda dos veces: PNG (fuente, sin doble compresión) y JPEG con la
calidad del dispositivo objetivo — Q100 para el Sony (C), Q95 para el Pixel (M) —
que es lo que exige que el detector "compresión = sintético" no funcione.

Uso: python src/gen/sample_lora.py --lora gen/lora/cotonet/final \
        --prompts gen/data/lld_cotonet/metadata.jsonl --per-prompt 2 --steps 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

SRC = Path(__file__).resolve().parents[2]
Q_BY_DEVICE = {"C": 100, "M": 95}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "models" / "sdxl"))
    ap.add_argument("--lora", required=True)
    ap.add_argument("--prompts", required=True, help="metadata.jsonl del dataset de entrenamiento")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-prompt", type=int, default=2)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers import StableDiffusionXLPipeline
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lora_util import load_unet_lora

    dev = "cuda"
    pipe = StableDiffusionXLPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                     variant=None, use_safetensors=True)
    load_unet_lora(pipe, args.lora)   # falla si no se inyecta (ver lora_util.py)
    pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    print("pipeline listo:", torch.cuda.get_device_name(0), "| lora:", args.lora, flush=True)

    items = [json.loads(l) for l in Path(args.prompts).read_text().splitlines() if l.strip()]
    if args.max_prompts:
        items = items[: args.max_prompts]
    outdir = Path(args.out) if Path(args.out).is_absolute() else SRC / args.out
    (outdir / "png").mkdir(parents=True, exist_ok=True)
    (outdir / "jpeg").mkdir(parents=True, exist_ok=True)

    rows = []
    for i, it in enumerate(items, 1):
        text = it["text"]
        dev_code = "M" if "Pixel" in text else "C"
        q = Q_BY_DEVICE.get(dev_code, 95)
        for k in range(args.per_prompt):
            g = torch.Generator(device=dev).manual_seed(args.seed + 1000 * i + k)
            im = pipe(prompt=text, num_inference_steps=args.steps,
                      guidance_scale=args.guidance, width=args.size, height=args.size,
                      generator=g).images[0]
            stem = f"{Path(it['file_name']).stem}_s{k}"
            im.save(outdir / "png" / f"{stem}.png")
            im.save(outdir / "jpeg" / f"{stem}_Q{q}.jpg", quality=q, subsampling=0)
            rows.append({"stem": stem, "prompt": text, "device": dev_code, "q": q,
                         "size": args.size, "steps": args.steps, "guidance": args.guidance})
        if i % 5 == 0 or i == len(items):
            print(f"  {i}/{len(items)} prompts x {args.per_prompt} = {len(rows)} imágenes", flush=True)

    import pandas as pd
    pd.DataFrame(rows).to_csv(outdir / "samples.csv", index=False)
    # rejilla de control de las 16 primeras
    files = sorted((outdir / "png").glob("*.png"))[:16]
    if files:
        tile = 256
        grid = Image.new("RGB", (4 * tile, ((len(files) + 3) // 4) * tile), "white")
        for j, f in enumerate(files):
            grid.paste(Image.open(f).resize((tile, tile), Image.BILINEAR), ((j % 4) * tile, (j // 4) * tile))
        (SRC / "results" / "figures").mkdir(parents=True, exist_ok=True)
        grid.save(SRC / "results" / "figures" / f"synthetic_{outdir.name}.png")
        print("rejilla:", SRC / "results" / "figures" / f"synthetic_{outdir.name}.png")
    print("total:", len(rows), "imágenes en", outdir)


if __name__ == "__main__":
    main()
