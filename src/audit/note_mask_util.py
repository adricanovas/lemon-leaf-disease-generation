"""Máscara de la nota manuscrita a partir de su caja, para taparla de verdad.

`note_boxes.csv` guarda la caja del blob más denso (pooling 40×40 + ventana 5×5), así
que **subestima** la extensión del papel: cubre el texto y poco más. Para enmascarar
hace falta la nota entera, así que se combina la caja (crecida) con la regla de color
crema y se dilata un poco.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def cream(a: np.ndarray) -> np.ndarray:
    """Píxeles de papel crema (R≈G, B claramente menor), en cualquier frame."""
    x = a.astype(np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return (r > 140) & (g > 135) & (b > 80) & (b < r - 20) & (g - b > 12) & (np.abs(r - g) < 25)


def note_mask(a: np.ndarray, box, box_frame_long: int = 768,
              grow: float = 0.6, dilate: int = 7) -> np.ndarray:
    """True donde está la nota, en el frame de `a` (que puede ser otro).

    box: (x0, y0, x1, y1) en el frame de `box_frame_long` px de lado largo.
    """
    sc = max(a.shape[0], a.shape[1]) / box_frame_long
    x0, y0, x1, y1 = [v * sc for v in box]
    w, h = x1 - x0, y1 - y0
    gx, gy = grow * w, grow * h
    X0, Y0 = int(max(0, x0 - gx)), int(max(0, y0 - gy))
    X1, Y1 = int(min(a.shape[1], x1 + gx)), int(min(a.shape[0], y1 + gy))
    m = np.zeros(a.shape[:2], bool)
    m[Y0:Y1, X0:X1] = cream(a[Y0:Y1, X0:X1])
    if dilate and m.any():
        mm = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * dilate + 1))
        m = np.asarray(mm) > 127
    return m
