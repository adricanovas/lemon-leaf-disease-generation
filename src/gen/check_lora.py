#!/usr/bin/env python3
"""Prueba de humo del LoRA: misma semilla y prompt con y sin el adaptador.

Si la imagen no cambia, el LoRA no está actuando (el fallo que invalidó las tandas de
muestreo hasta el 2026-11-11, ver lora_util.py). Sale con código 1 en ese caso, para que los
jobs de muestreo encadenados con afterok no lleguen a ejecutarse.

Uso: python src/gen/check_lora.py --lora gen/lora/cotonet/final gen/lora/frames_cotonet/final
Salida: results/figures/lora_check_<nombre>.png (sin LoRA | con LoRA) y una línea por LoRA.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lora_util import load_unet_lora  # noqa: E402

ROOT = HERE.parents[1]
PROMPT = ("a macro photograph of a lemon leaf with white cottony mealybug colonies on the leaf, "
          "shot with a Sony RX100 VII compact camera, campaign C5, orchard F1 sector S2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "models" / "sdxl"))
    ap.add_argument("--lora", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--min-diff", type=float, default=2.0, help="media |Δpíxel| mínima (0-255)")
    args = ap.parse_args()
    from diffusers import StableDiffusionXLPipeline

    ok = True
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for path in args.lora:
        pipe = StableDiffusionXLPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                         use_safetensors=True).to("cuda")
        pipe.set_progress_bar_config(disable=True)

        def gen():
            g = torch.Generator("cuda").manual_seed(0)
            return pipe(PROMPT, num_inference_steps=args.steps, guidance_scale=5.0,
                        width=1024, height=1024, generator=g).images[0]

        base = gen()
        n = load_unet_lora(pipe, ROOT / path)
        tuned = gen()
        diff = float(np.abs(np.asarray(base, np.float32) - np.asarray(tuned, np.float32)).mean())
        name = Path(path).parent.name
        both = Image.new("RGB", (2048, 1024))
        both.paste(base, (0, 0)); both.paste(tuned, (1024, 0))
        both.resize((1024, 512)).save(out / f"lora_check_{name}.png")
        verdict = "OK" if diff >= args.min_diff else "FALLO: el LoRA no cambia la imagen"
        print(f"{name}: {n} capas LoRA | media |Δ| = {diff:.2f} | {verdict}", flush=True)
        ok &= diff >= args.min_diff
        del pipe
        torch.cuda.empty_cache()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
