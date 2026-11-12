#!/usr/bin/env python3
"""Fig. ejemplos: escenas reales de LLD (fila a) y Cotonet sintético por arma (fila b).

(a) Una imagen por clase, la de fracción de hoja mediana dentro de su clase (no la más
    bonita), recortada a un cuadrado centrado en la hoja (máscara SAM 2, contorno azul). El
    recorte no puede contener la nota manuscrita (caja del detector crecida ∩ color crema,
    src/audit/note_mask_util.py): si la toca, se reduce el margen. El título da la fracción
    de hoja en el encuadre completo.
(b) Cotonet real (recorte de la hoja de C5) frente a una muestra de cada arma: SDXL+LoRA en
    encuadre completo y en recorte, inpainting sobre fondo real de C1-C4 y copiar-pegar.
    Se recortan igual, alrededor de la(s) hoja(s) (segmentación por color verde), sin la nota
    regenerada ni el parche blanco con que se enmascaró la nota. La muestra es la primera de
    cada directorio (orden de fichero) que admite ese recorte, sin selección visual.

Entradas: Lemon/metadata.csv, Lemon/images, masks/leaf/*.png (SAM 2, frame de 768 px),
          results/tables/{note_boxes,segmentation_stats}.csv, gen/samples/*/png.
Salida:   <paper>/figures/examples.png y results/figures/examples.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import sys

from style import INK, ROOT, TABLES, TEXT_W, save, setup

sys.path.insert(0, str(ROOT / "src" / "audit"))
from note_mask_util import note_mask  # noqa: E402  (caja crecida ∩ color crema, como el generador)

LONG = 768                      # frame de referencia de note_boxes.csv y de las máscaras
PANEL_PX = 420                  # resolución de cada viñeta dentro de la figura
CLASSES = [("Cotonet", "Mealybug (cotonet)"), ("Thrips", "Thrips"),
           ("RedMite", "Red mite"), ("MagnesiumDeficiency", "Mg deficiency"), ("Healthy", "Healthy")]
# los directorios *_v2 son el re-muestreo con el LoRA cargado de verdad (src/gen/lora_util.py);
# los originales sin _v2 se muestrearon con SDXL base (LoRA no aplicado) y NO se usan
# {tgt}: campaña de Cotonet y {bg}: las demás, leídas de Lemon/metadata.csv
SYNTH = [("frames_cotonet_v2", "SDXL + LoRA\nfull frame"), ("cotonet_v2", "SDXL + LoRA\nleaf crop"),
         ("inpaint_cotonet_v2", "LoRA inpainting\non real {bg} background"),
         ("copypaste_cotonet", "copy-paste of a real {tgt} leaf\non real {bg} background")]
LEAF_C = "#2a78d6"


def load_frame(rel: str, long: int = LONG) -> Image.Image:
    im = Image.open(ROOT / "Lemon" / rel)
    im.draft("RGB", (long, long))           # decodifica reducido: 5472 px sin draft es 10x más lento
    im = im.convert("RGB")
    w, h = im.size
    s = long / max(w, h)
    return im.resize((round(w * s), round(h * s)), Image.LANCZOS)


PAD = 0.30                      # margen alrededor de la hoja, en fracción del lado de su caja


def note_like(im: Image.Image, leaf: np.ndarray) -> np.ndarray:
    """Nota y parche de enmascarado: crema-amarillo poco saturado o blanco puro, fuera de la hoja."""
    a = np.asarray(im.convert("RGB")).astype(int)
    h, s, v = np.moveaxis(np.asarray(im.convert("HSV")).astype(int), -1, 0)
    cream = (h >= 25) & (h < 50) & (s >= 40) & (v >= 150)
    white = (a >= 248).all(-1)
    m = ndimage.binary_opening((cream | white) & ~ndimage.binary_dilation(leaf, iterations=3),
                               iterations=2)
    return ndimage.binary_dilation(m, iterations=4)


def _square(mask, avoid, pad):
    """Cuadrado que contiene la caja de la hoja; entre los que no tocan `avoid`, el más centrado.

    Se prueba de mayor a menor margen; con cada margen el cuadrado puede desplazarse mientras
    siga conteniendo la hoja entera.
    """
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
    side0 = max(bx1 - bx0, by1 - by0)
    if avoid is not None:
        ii = np.pad(avoid.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    for p in np.linspace(pad, 0.02, 15):
        side = int(min(side0 * (1 + 2 * p), w, h))
        xr = np.arange(max(0, bx1 - side), min(bx0, w - side) + 1)
        yr = np.arange(max(0, by1 - side), min(by0, h - side) + 1)
        if not len(xr) or not len(yr):
            continue
        X, Y = np.meshgrid(xr, yr)
        if avoid is None:
            hit = np.zeros_like(X, bool)
        else:
            hit = (ii[Y + side, X + side] - ii[Y, X + side] - ii[Y + side, X] + ii[Y, X]) > 0
        if (~hit).any():
            d = np.where(hit, np.inf, (X + side / 2 - cx) ** 2 + (Y + side / 2 - cy) ** 2)
            k = np.unravel_index(np.argmin(d), d.shape)
            x0, y0 = int(X[k]), int(Y[k])
            return (x0, y0, x0 + side, y0 + side), True
    x0 = int(np.clip(cx - side / 2, 0, w - side)); y0 = int(np.clip(cy - side / 2, 0, h - side))
    return (x0, y0, x0 + side, y0 + side), False


def leaf_box(mask: np.ndarray, avoid: np.ndarray | None = None, pad: float = PAD):
    """Cuadrado (x0, y0, x1, y1) centrado en la hoja, dentro de la imagen y sin tocar `avoid`.

    Devuelve None si la nota cae dentro incluso con margen mínimo.
    """
    box, ok = _square(mask, avoid, pad)
    return box if ok else None


def green_mask(im: Image.Image) -> np.ndarray:
    """Hoja(s) de una imagen sintética: píxeles verdes/amarillo-verdosos saturados.

    El tono del verde (PIL: 0-255) excluye la nota crema-amarilla, el papel gris y el parche
    blanco; se quedan las componentes de al menos el 15 % de la mayor (puede haber 2 hojas).
    """
    h, s, v = np.moveaxis(np.asarray(im.convert("HSV")).astype(int), -1, 0)
    m = ndimage.binary_opening((h >= 50) & (h <= 120) & (s >= 70) & (v >= 40), iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        raise SystemExit("no se encuentra la hoja en una muestra sintética")
    area = ndimage.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.flatnonzero(area >= 0.15 * area.max()))


def panel(im: Image.Image, box, px: int = PANEL_PX) -> Image.Image:
    return im.crop(box).resize((px, px), Image.LANCZOS)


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

    fig, axes = plt.subplots(2, 5, figsize=(TEXT_W, 3.55), gridspec_kw={"wspace": 0.04, "hspace": 0.30})
    cotonet_leaf = None
    for ax, (label, name) in zip(axes[0], CLASSES):
        row = pick(meta, seg, boxes, label)
        rec = meta.set_index("image_id").loc[row.image_id]
        im = load_frame(rec.relative_path)
        mask = np.asarray(Image.open(ROOT / "masks/leaf" / f"{row.image_id}.png").convert("L")
                          .resize(im.size, Image.NEAREST)) > 127
        b = boxes.set_index("image_id").loc[row.image_id]
        nm = note_mask(np.asarray(im), (b.x0, b.y0, b.x1, b.y1), LONG)
        avoid = nm | note_like(im, mask)
        box = leaf_box(mask, avoid=avoid) or leaf_box(mask)   # si no se puede, mejor ver la hoja
        if box == leaf_box(mask) and avoid[box[1]:box[3], box[0]:box[2]].any():
            print(f"  aviso: la nota entra en el recorte de {row.image_id}")
        # recorte a más resolución que el frame de 768 px para que se vea el síntoma
        big = load_frame(rec.relative_path, 2048)
        k = big.size[0] / im.size[0]
        ax.imshow(panel(big, tuple(round(c * k) for c in box)))
        sub = mask[box[1]:box[3], box[0]:box[2]].astype(float)
        ax.contour(np.asarray(Image.fromarray(sub).resize((PANEL_PX, PANEL_PX), Image.BILINEAR)),
                   levels=[0.5], colors=[LEAF_C], linewidths=0.9)
        ax.set_title(f"{name}\n{rec.campaign} · dev. {rec.device_code} · leaf "
                     f"{100 * row.leaf_fraction:.1f}%", fontsize=6.5, pad=2)
        if label == "Cotonet":            # referencia real para la fila (b), sin contorno
            cotonet_leaf = big.crop(tuple(round(c * k) for c in (leaf_box(mask, avoid=avoid, pad=0.04) or box)))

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
        for f in files:                    # primera muestra (orden de fichero) recortable sin nota
            im = Image.open(f).convert("RGB")
            leaf = green_mask(im)
            box = leaf_box(leaf, avoid=note_like(im, leaf))
            if box is not None:
                break
        else:
            raise SystemExit(f"ninguna muestra de gen/samples/{d}/png se puede recortar sin la nota")
        print(f"  {d}: {f.name}")
        panels.append((panel(im, box), name.format(tgt=tgt, bg=bg)))
    for ax, (im, name) in zip(axes[1], panels):
        ax.imshow(im if im.size == (PANEL_PX, PANEL_PX) else panel(im, (0, 0) + im.size))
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
