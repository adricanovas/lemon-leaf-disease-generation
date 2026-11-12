#!/usr/bin/env python3
"""LoRA de SDXL por clase, entrenado sobre los recortes de `prepare_gen_dataset.py`.

Entrenador mínimo y explícito (diffusers + peft) en vez del script de ejemplo:
menos piezas que se puedan desalinear con la versión de transformers.

Qué hace:
  - SDXL base local (unet + vae + dos text encoders), todo congelado;
  - LoRA (rango configurable) sólo en las proyecciones de atención del UNet;
  - prompt: el caption del jsonl (clase + síntoma + dispositivo + campaña + finca);
  - pérdida epsilon estándar, bf16 en el UNet, LoRA en fp32;
  - guarda el adaptador cada `--save-every` pasos y al final.

Uso:
  python src/gen/train_lora_sdxl.py --data-dir gen/data/lld_cotonet \
      --output-dir gen/lora/cotonet --steps 1200
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))


class CropDataset(Dataset):
    def __init__(self, root: Path, resolution: int, flip: bool = True):
        self.root = root
        self.res = resolution
        self.flip = flip
        self.items = [json.loads(l) for l in (root / "metadata.jsonl").read_text().splitlines() if l.strip()]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        im = Image.open(self.root / it["file_name"]).convert("RGB")
        # center crop cuadrado + resize
        w, h = im.size
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize(
            (self.res, self.res), Image.LANCZOS)
        a = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
        a = torch.from_numpy(a).permute(2, 0, 1)
        if self.flip and torch.rand(1).item() < 0.5:
            a = torch.flip(a, dims=[2])
        return {"pixel_values": a, "text": it["text"]}


def collate(batch):
    return {"pixel_values": torch.stack([b["pixel_values"] for b in batch]),
            "text": [b["text"] for b in batch]}


def encode(enc1, enc2, tok1, tok2, prompts, device):
    e1 = tok1(prompts, padding="max_length", max_length=tok1.model_max_length,
              truncation=True, return_tensors="pt").to(device)
    e2 = tok2(prompts, padding="max_length", max_length=tok2.model_max_length,
              truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        h1 = enc1(e1.input_ids, output_hidden_states=True).hidden_states[-2]
        o2 = enc2(e2.input_ids, output_hidden_states=True)
        h2 = o2.hidden_states[-2]
        prompt_embeds = torch.cat([h1, h2], dim=-1)
        pooled = o2[0]
    return prompt_embeds, pooled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path.home() / "models" / "sdxl"))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup", type=int, default=50)
    args = ap.parse_args()

    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

    m = Path(args.model)
    noise_sched = DDPMScheduler.from_pretrained(m, subfolder="scheduler")
    tok1 = AutoTokenizer.from_pretrained(m, subfolder="tokenizer")
    tok2 = AutoTokenizer.from_pretrained(m, subfolder="tokenizer_2")
    enc1 = CLIPTextModel.from_pretrained(m, subfolder="text_encoder").to(dev, torch.bfloat16).eval()
    enc2 = CLIPTextModelWithProjection.from_pretrained(m, subfolder="text_encoder_2").to(dev, torch.bfloat16).eval()
    vae = AutoencoderKL.from_pretrained(m, subfolder="vae").to(dev, torch.bfloat16).eval()
    unet = UNet2DConditionModel.from_pretrained(m, subfolder="unet").to(dev, torch.bfloat16)
    for p in list(unet.parameters()) + list(vae.parameters()) + list(enc1.parameters()) + list(enc2.parameters()):
        p.requires_grad_(False)

    cfg = LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
                     target_modules=["to_q", "to_k", "to_v", "to_out.0"])
    unet = get_peft_model(unet, cfg)
    unet.print_trainable_parameters()
    unet.train()

    ds = CropDataset(Path(args.data_dir), args.resolution)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4,
                    collate_fn=collate, drop_last=True, pin_memory=True)
    print(f"dataset: {len(ds)} recortes | pasos: {args.steps} | batch {args.batch} x accum {args.grad_accum}", flush=True)

    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) if s < args.steps else 1.0)

    res = args.resolution
    time_ids = torch.tensor([[res, res, 0, 0, res, res]] * args.batch, device=dev)
    vae_scale = 2 ** (len(vae.config.block_out_channels) - 1)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step, micro = 0, 0
    running = 0.0
    while step < args.steps:
        for batch in dl:
            with torch.no_grad():
                px = batch["pixel_values"].to(dev, dtype=torch.bfloat16)
                latents = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
                prompt_embeds, pooled = encode(enc1, enc2, tok1, tok2, batch["text"], dev)
                noise = torch.randn_like(latents)
                ts = torch.randint(0, noise_sched.config.num_train_timesteps,
                                   (latents.shape[0],), device=dev).long()
                noisy = noise_sched.add_noise(latents, noise, ts)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = unet(noisy, ts, encoder_hidden_states=prompt_embeds,
                            added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids[:latents.shape[0]]}).sample
                loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
            (loss / args.grad_accum).backward()
            running += loss.item()
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    print(f"  paso {step}/{args.steps} loss {running / (20 * args.grad_accum):.4f} "
                          f"lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f} s, "
                          f"{(time.time() - t0) / step:.2f} s/paso)", flush=True)
                    running = 0.0
                if step % args.save_every == 0 or step == args.steps:
                    sub = outdir / f"step_{step}"
                    unet.save_pretrained(sub)
                    print(f"  guardado {sub}", flush=True)
            if step >= args.steps:
                break

    unet.save_pretrained(outdir / "final")
    (outdir / "training_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"fin: {step} pasos en {(time.time() - t0) / 60:.1f} min -> {outdir}")


if __name__ == "__main__":
    main()
