"""Carga de los LoRA de `train_lora_sdxl.py` en un pipeline de diffusers, con verificación.

El entrenador guarda el adaptador con `peft` (`unet.save_pretrained`), así que las claves son
`base_model.model.<módulo>.lora_A.weight`. `pipe.load_lora_weights(dir)` busca el prefijo
`unet.` y, si no lo encuentra, **no carga nada y sólo avisa** ("No LoRA keys associated to
UNet2DConditionModel found"): el muestreo sigue con SDXL base. Eso pasó en todas las tandas
hasta el 2026-11-11 (los directorios de 1k y 3k pasos salieron idénticos byte a byte).

`load_unet_lora` renombra las claves al formato que espera diffusers y **falla** si después
no hay ninguna capa LoRA inyectada en la UNet.
"""
from __future__ import annotations

from pathlib import Path

PEFT_PREFIX = "base_model.model."


def lora_layers(unet) -> int:
    return sum(1 for n, _ in unet.named_modules() if n.endswith("lora_A"))


def load_unet_lora(pipe, path: str | Path, adapter_name: str = "lld") -> int:
    from safetensors.torch import load_file

    p = Path(path)
    sd = load_file(str(p / "adapter_model.safetensors" if p.is_dir() else p))
    if any(k.startswith(PEFT_PREFIX) for k in sd):
        sd = {"unet." + k[len(PEFT_PREFIX):]: v for k, v in sd.items()}
    before = lora_layers(pipe.unet)
    pipe.load_lora_weights(sd, adapter_name=adapter_name)
    n = lora_layers(pipe.unet) - before
    if n <= 0:
        raise RuntimeError(f"LoRA {p} no se inyectó en la UNet (0 capas): claves no reconocidas")
    print(f"LoRA cargado: {p} | {n} capas LoRA en la UNet | {len(sd)} tensores", flush=True)
    return n
