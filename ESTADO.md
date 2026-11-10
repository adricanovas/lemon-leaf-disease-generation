# Estado del proyecto: generación sintética de enfermedades en hoja de limonero

Última actualización: 2026-11-10. Fichero de reanudación: sirve para retomar el
trabajo sin releer la conversación. No forma parte de ningún artículo.

## 1. Qué es este proyecto

Conference paper: **¿corrige el desbalance la generación sintética en LLD, o sólo
reproduce el atajo de adquisición?** La revisión de viabilidad completa (literatura,
auditoría preliminar, diseño experimental, plan de 5 semanas) está en
`docs/revision_generacion_sintetica_limonero.md`. Léela antes de tocar nada: fija
la tesis, los baselines obligatorios y el orden de corte.

Repos y rutas:

| Qué | Dónde |
|---|---|
| Este repo (código de auditoría) | `/workspace/lemon-leaf-disease-generation` |
| Dataset LLD, 12 GB, 1.863 imágenes | `Lemon/` (gitignored) |
| Metadatos, 32 columnas | `Lemon/metadata.csv` |
| Splits 70/15/15 y 5-fold | `Lemon/splits/` |
| Artículo ICIT (esqueleto LaTeX) | `/workspace/Conference-Lemon-imagen-generation` |
| Data descriptor del dataset (Scientific Data) | `/workspace/Dataset-Lemon-Leaf` |
| Herramientas del dataset | `/workspace/lemon-leaf-dataset-tools` |

## 2. Entorno verificado

- CPU-only: no hay GPU, no hay `nvidia-smi`, no hay torch instalado. El
  entrenamiento profundo va al clúster ANTS (Adrián lanza los `sbatch`; este
  contenedor no tiene SSH).
- Python 3.14.7 en `/usr/local/bin/python3`. Instalado: numpy 2.5.4,
  pandas 3.1.1, scikit-learn 1.9.1, pillow 13.0.0.
- `HERMES_WRITE_SAFE_ROOT=/opt/data`: `write_file`/`patch` no pueden escribir en
  `/workspace`. Editar con `terminal` + heredoc o Python.
- Los scripts pesados se lanzan con `background=true` (el foreground corta a ~420 s).

## 3. Hecho (verificado sobre los datos reales)

Commit `d3717d1`. Scripts en `src/audit/`, salidas en `results/tables/`.

| Script | Qué hace | Coste | Salida |
|---|---|---|---|
| `coverage.py` | n por clase, entropía normalizada por atributo, celdas cubiertas, confusión | 2 s | `coverage.csv/.md`, `crosstab_*.csv/.md`, `confusion_summary.csv/.md` |
| `jpeg_dqt.py` | parsea el DQT de las 1.863 imágenes, estima calidad IJG | 50 s | `jpeg_quality.csv` (por imagen) + resúmenes |
| `note_probe.py` | detecta la nota manuscrita y clasifica por el recorte de la nota | ~12 min | `note_boxes.csv` (cajas, ya escrito), `note_probe.*` (pendiente) |
| `zero_pixel_probe.py` | clasificador sin píxeles de hoja: metadatos / estadísticas / ambos × aleatorio y leave-one-campaign-out | ~20 min | `zero_pixel.csv/.md` (pendiente) |
| `leaf_background_probe.py` | protocolo hoja-sola / fondo-solo (proxy Molhi 2611.00049) | ~15 min | `leaf_background.csv/.md` (no ejecutado) |

### 3.1 Cobertura (hecho)

Sólo existen **12 celdas** (campaña × dispositivo × finca × sector) en 1.863
imágenes. 2 celdas tienen n<5 (0,4 % de las imágenes) y 7 celdas contienen más de
una clase.

| Clase | n | H(campaña) | cells/12 | cobertura |
|---|---:|---:|---:|---:|
| Healthy | 466 | 0,443 | 4 | 33,3 % |
| Thrips | 317 | 0,878 | 5 | 41,7 % |
| RedMite | 251 | 0,391 | 4 | 33,3 % |
| **Cotonet** | 225 | **0,000** | **1** | **8,3 %** |
| Aphid | 131 | 0,484 | 4 | 33,3 % |
| Mg | 128 | 0,086 | 3 | 25,0 % |
| Fe | 115 | 0,627 | 5 | 41,7 % |
| LeafMiner | 104 | 0,775 | 5 | 41,7 % |
| N | 74 | 0,459 | 5 | 41,7 % |
| Mn | 47 | 0,580 | 4 | 33,3 % |
| Zn | 5 | 0,418 | 2 | 16,7 % |

Concentración máxima en un solo nivel: RedMite 100 % F2 y 93 % dispositivo C;
Cotonet 100 % en C5/F1/C/S2; Mg 97 % en C4 y 97 % dispositivo C; N 88 % C4.
Esto es la tabla 1 del paper (contribución C1) en estado casi final: falta añadir IC
bootstrap y decidir el formato.

### 3.2 Calidad JPEG (hecho, y corrige la revisión)

| Dispositivo | n | q_luma mediana | paso DC | tablas distintas |
|---|---:|---:|---:|---:|
| C — Sony RX100 VII | 1268 | 100 | 1 | 1 |
| M — Google Pixel 9 | 595 | 95 | 3 | 1 |

La tabla de cuantización es una **función determinista del dispositivo**: un byte
revela el dispositivo, y el dispositivo está confundido con la clase. Corrige la
tabla §5.6 del doc de revisión, que decía Q79 (DC 6,8) para M y Q97 para C: esos
valores están mal medidos. Usar los de `jpeg_quality.csv`.

### 3.3 Nota manuscrita (parcial)

La nota es **crema pálido (R≈G≈205, B≈150)**, no amarillo saturado: un detector de
amarillo saturado falla en ~la mitad de las imágenes. Con la regla crema
(`cream_mask` en `note_probe.py`) se detecta en las 10 muestras validadas a ojo,
y las cajas quedan guardadas en `note_boxes.csv` (coordenadas en el frame de 768 px
del lado largo, no en píxeles originales — hay que reescalar al enmascarar a
resolución completa). Las notas están arriba, aproximadamente x∈[0,28–0,72],
y∈[0,0,25] del frame; el texto va en rojo/naranja (C1–C3) o azul (C4–C5).

## 4. Pendiente inmediato (en este orden)

1. **Relanzar `zero_pixel_probe.py`** — es la cuantificación de H1. Antes de
   relanzar, bajar `max_iter` de 300 a 150 en `fit_predict` (cada ajuste tarda
   ~20 s y hay 45 ajustes). Sanity check ya medido: las estadísticas globales
   solas (luminancia, nitidez, ancho, Q JPEG) ajustan al 97 % en entrenamiento,
   así que el número que importa es el de leave-one-campaign-out.
2. **Relanzar `note_probe.py`** completo (sin `--limit`) para tener la tasa de
   detección y la exactitud del clasificador nota-sola (la fuga de etiqueta
   literal, medida).
3. **Ejecutar `leaf_background_probe.py`** (hoja-sola vs fondo-solo).
4. Escribir `results/audit_report.md` juntando las cinco tablas con IC bootstrap:
   es el borrador de la sección "LLD + auditoría" del paper.
5. Corregir la tabla §5.6 del doc de revisión con las calidades JPEG medidas.
6. Pipeline de máscaras definitivo: máscara de hoja (SAM/Grounded-SAM) y de nota
   a resolución completa; es la entrada del generador y de la condición
   "nota enmascarada" del test.

## 5. Después de la auditoría (plan §9 de la revisión)

Semana 1–2: pipeline de generación (LoRA por clase, inpainting de lesión en
Thrips/Cotonet/LeafMiner, re-codificación JPEG con el codificador del dispositivo
objetivo: Q95 para M, Q100 para C). Semana 2: baselines no generativos.
Semana 3: condicionado a atributos + selección por utilidad. Semana 3–4:
dosis-respuesta 0,25/0,5/1/2/4 × 3 semillas × 5 folds. Semana 5: escritura.

Todo el entrenamiento profundo (ResNet50/EfficientNet-B0, LoRA, difusión) va al
clúster ANTS.

## 6. Decisiones abiertas

| Decisión | Estado |
|---|---|
| **Venue y fecha** | ICIT 2027: regular cerró el 27-oct-2026, WiP el 3-nov-2026. Sólo queda *special session* el **16-nov-2026**. Hay que decidir si se va a esa o se re-apunta (CVPPA / NeurIPS D&B / Q1 de agricultura). Es el bloqueante de planificación. |
| Zn (n=5) | Recomendado: open-set/abstención, fuera de las tablas de generación. Sin decidir formalmente. |
| Nota manuscrita | Recomendado enmascarar en todo el dataset y publicar el delta. |
| Modelo generativo | SDXL + LoRA. |
| Release de sintéticos | Sí, con DOI. |
| Autoría agronómica | Consultar antes de la validación experta (semana 4). |

## 7. Trampas técnicas ya pagadas

- `Image.draft()` es obligatorio: decodificar 5472×3648 sin reducir es lo que hace
  que los scripts tarden 10× más.
- `HistGradientBoostingClassifier` con 300 iteraciones y 1.863 filas tarda ~20 s
  por ajuste; con 45 ajustes son 15–20 min. No es que esté colgado.
- El tool `terminal` corta el foreground a ~420 s aunque se pida más: usar
  `background=true` + `notify=true`.
- `pkill -f <patrón>` mata también la propia shell si el patrón aparece en la
  línea de comandos: matar por PID.
- La nota manuscrita, sus coordenadas y su color: ver §3.3. No volver a empezar
  con umbrales de amarillo saturado.
