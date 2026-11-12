"""Estilo común de las figuras del paper (IEEEtran, dos columnas).

Todas las figuras del artículo se generan con código, en PNG, desde los CSV de resultados
(`results/tables/dose_*.csv`, `results/preds/preds_*.csv`, ...)
y las imágenes de `Lemon/`, `masks/` y `gen/samples/`; ninguna se edita a mano.
Colores: ranuras categóricas fijas de la paleta de referencia (dataviz), una por *arma*
y la misma en todas las figuras; además cada serie lleva marcador y estilo de línea
propios, para que la identidad no dependa sólo del color (impresión en gris, daltonismo).
"""
from __future__ import annotations

import os
from pathlib import Path

import sys

import matplotlib as mpl

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
PAPER_FIG = Path(os.environ.get("PAPER_FIG_DIR", ROOT.parent / "Conference-Lemon-imagen-generation" / "figures"))
LOCAL_FIG = ROOT / "results" / "figures"
PREDS = ROOT / "results" / "preds"
# cargadores en memoria de src/gen (no escriben CSV intermedios)
sys.path.insert(0, str(ROOT / "src" / "gen"))

COL_W = 3.5     # ancho de columna IEEEtran (in)
TEXT_W = 7.16   # ancho de página a dos columnas (in)

INK = "#1f1f1e"
MUTED = "#6b6a64"
GRID = "#e4e3de"

# arma -> (etiqueta en inglés, color, marcador, estilo de línea)
ARMS = {
    "copiar-pegar hojas reales":     ("copy-paste (real leaves)", "#2a78d6", "o", "-"),
    "inpainting (fondo real)":       ("inpainting (real background)", "#eb6834", "s", "-"),
    "difusión (recortes de hoja)":   ("SDXL LoRA, leaf crops", "#1baf7a", "^", "--"),
    "difusión (encuadre completo)":  ("SDXL LoRA, full frame", "#eda100", "v", ":"),
    "remuestreo de reales":          ("re-sampling (real)", "#6250d6", "D", "-"),
    "mixup":                         ("mixup", "#e87ba4", "P", "-"),
}


def setup() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def save(fig, name: str, out_dir: Path | None = None, dpi: int = 300) -> list[Path]:
    """Guarda la figura en PNG en el repo del paper (la que incluye LaTeX) y copia en results/figures."""
    outs = []
    for d in (out_dir or PAPER_FIG, LOCAL_FIG):
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.png"
        fig.savefig(p, dpi=dpi)
        outs.append(p)
    return outs
