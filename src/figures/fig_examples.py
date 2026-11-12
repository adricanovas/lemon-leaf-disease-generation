#!/usr/bin/env python3
"""Fig. ejemplos: escenas reales de LLD (fila a) y Cotonet sintético por arma (fila b).

(a) Una imagen por clase, la de fracción de hoja mediana dentro de su clase (no la más
    bonita): contorno de la máscara SAM 2 de la hoja (azul) y de la nota manuscrita
    (naranja, discontinuo; caja del detector crecida ∩ color crema, src/audit/note_mask_util.py).
    Muestra lo que mide la auditoría: la hoja ocupa ~5 % del encuadre y la nota está ahí.
(b) Cotonet real (recorte de la hoja de C5) frente a una muestra de cada arma: SDXL+LoRA en
    encuadre completo y en recorte, inpainting sobre fondo real de C1-C4 y copiar-pegar.
    Las muestras son las primeras de cada directorio (orden de fichero), sin seleccionar.

Entradas: Lemon/metadata.csv, Lemon/images, masks/leaf/*.png (SAM 2, frame de 768 px),
          results/tables/{note_boxes,segmentation_stats}.csv, gen/samples/*/png.
Salida:   <paper>/figures/examples.pdf y results/figures/examples.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import sys

from style import INK, ROOT, TABLES, TEXT_W, save, setup

sys.path.insert(0, str(ROOT / "src" / "audit"))
from note_mask_util import note_mask  # noqa: E402  (caja crecida ∩ color crema, como el generador)

LONG = 768                      # frame de referencia de note_boxes.csv y de las máscaras
PANEL_PX = 420                  # resolución de cada viñeta dentro del PDF
CLASSES = [("Cotonet", "Mealybug (cotonet)"), ("Thrips", "Thrips"),
           ("RedMite", "Red mite"), ("MagnesiumDeficiency", "Mg deficiency"), ("Healthy", "Healthy")]
# los directorios *_v2 son el re-muestreo con el LoRA cargado de verdad (src/gen/lora_util.py);
# los originales sin _v2 se muestrearon con SDXL base (LoRA no aplicado) y NO se usan
# {tgt}: campaña de Cotonet y {bg}: las demás, leídas de Lemon/metadata.csv
SYNTH = [("frames_cotonet_v2", "SDXL + LoRA\nfull frame"), ("cotonet_v2", "SDXL + LoRA\nleaf crop"),
         ("inpaint_cotonet_v2", "LoRA inpainting\non real {bg} background"),
         ("copypaste_cotonet", "copy-paste of a real {tgt} leaf\non real {bg} background")]
NOTE_C = "#eb6834"
LEAF_C = "#2a78d6"


def load_frame(rel: str, long: int = LONG) -> Image.Image:
    im = Image.open(ROOT / "Lemon" / rel)
    im.draft("RGB", (long, long))           # decodifica reducido: 5472 px sin draft es 10x más lento
    im = im.convert("RGB")
    w, h = im.size
    s = long / max(w, h)
    return im.resize((round(w * s), round(h * s)), Image.LANCZOS)


def square(im: Image.Image, px: int = PANEL_PX) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize(
        (px, px), Image.LANCZOS)


def pick(meta, seg, boxes, label):
    """Imagen de fracción de hoja mediana de la clase, con nota detectada y máscara."""
    ids = meta[meta.label == label].image_id
    s = seg[seg.image_id.isin(ids)].merge(boxes[["image_id", "note_found"]], on="image_id")
    has_mask = np.array([(ROOT / "masks/leaf" / f"{i}.png").exists() for i in s.image_id])
    s = s[(s.note_found == 1).to_numpy() & has_mask]
    if s.empty:
        raise SystemExit(f"sin imágenes de {label} con nota y máscara (¿falta masks/leaf?)")
    s = s.sort_values("leaf_fraction").reset_index(drop=True)
    return s.iloc[len(s) // 2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    setup()
    meta = pd.read_csv(ROOT / "Lemon" / "metadata.csv")
    seg = pd.read_csv(TABLES / "segmentation_stats.csv")
    boxes = pd.read_csv(TABLES / "note_boxes.csv")

    fig, axes = plt.subplots(2, 5, figsize=(TEXT_W, 3.15),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.30, "height_ratios": [0.68, 1]})
    cotonet_leaf = None
    for ax, (label, name) in zip(axes[0], CLASSES):
        row = pick(meta, seg, boxes, label)
        rec = meta.set_index("image_id").loc[row.image_id]
        im = load_frame(rec.relative_path)
        mask = np.asarray(Image.open(ROOT / "masks/leaf" / f"{row.image_id}.png").convert("L")
                          .resize(im.size, Image.NEAREST)) > 127
        b = boxes.set_index("image_id").loc[row.image_id]
        nm = note_mask(np.asarray(im), (b.x0, b.y0, b.x1, b.y1), LONG)
        if im.size[1] > im.size[0]:       # el Pixel guarda en vertical: se gira sólo para mostrar
            im = im.transpose(Image.ROTATE_90)
            mask = np.rot90(mask)
        ax.imshow(im)
        ax.contour(mask, levels=[0.5], colors=[LEAF_C], linewidths=0.9)
        if nm.shape != mask.shape:
            nm = np.rot90(nm)
        ax.contour(nm, levels=[0.5], colors=[NOTE_C], linewidths=0.9, linestyles="--")
        ax.set_title(f"{name}\n{rec.campaign} · dev. {rec.device_code} · leaf "
                     f"{100 * row.leaf_fraction:.1f}%", fontsize=6.5, pad=2)
        if label == "Cotonet":            # recorte a más resolución para que se vea el síntoma
            big = load_frame(rec.relative_path, 2048)
            k = big.size[0] / im.size[0]
            ys, xs = np.nonzero(mask)
            cx, cy = (xs.min() + xs.max()) / 2 * k, (ys.min() + ys.max()) / 2 * k
            half = (max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 12) * k
            cotonet_leaf = big.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))

    tgt_camps = sorted(meta[meta.label == "Cotonet"].campaign.unique())
    bg_camps = sorted(set(meta.campaign) - set(tgt_camps))
    tgt = "/".join(tgt_camps)
    bg = f"{bg_camps[0]}–{bg_camps[-1]}" if len(bg_camps) > 1 else bg_camps[0]
    panels = [(cotonet_leaf, f"real Cotonet leaf\n({tgt}, zoom)")]
    for d, name in SYNTH:
        files = sorted((ROOT / "gen/samples" / d / "png").glob("*.png"))
        if not files:
            raise SystemExit(f"faltan muestras en gen/samples/{d}/png: genera con "
                             "src/gen/sample_lora.py / make_inpaint.py / make_copypaste.py")
        panels.append((Image.open(files[0]).convert("RGB"), name.format(tgt=tgt, bg=bg)))
    for ax, (im, name) in zip(axes[1], panels):
        ax.imshow(square(im))
        ax.set_title(name, fontsize=6.5, pad=2)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#c9c8c2"); sp.set_linewidth(0.5)
    for ax, lab in ((axes[0, 0], "(a)"), (axes[1, 0], "(b)")):
        bb = ax.get_position()
        fig.text(bb.x0 - 0.012, bb.y1, lab, fontsize=8, weight="bold", color=INK,
                 ha="right", va="top")
    for p in save(fig, "examples", Path(args.out_dir) if args.out_dir else None):
        print(p)


if __name__ == "__main__":
    main()
