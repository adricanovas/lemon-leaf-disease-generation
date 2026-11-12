# Estado del proyecto: generación sintética de enfermedades en hoja de limonero

Última actualización: 2026-11-12. Fichero de reanudación: sirve para retomar el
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

Base: commit `d3717d1`; la tanda del clúster del 2026-11-10 (jobs 34929-34932) añade
`note_cnn.py` y todas las salidas que faltaban. Scripts en `src/audit/`, salidas en
`results/tables/`.

| Script | Qué hace | Coste en el nodo | Salida |
|---|---|---|---|
| `coverage.py` | n por clase, entropía normalizada por atributo, celdas cubiertas, confusión | 2 s | `coverage.csv/.md`, `crosstab_*.csv/.md`, `confusion_summary.csv/.md` |
| `jpeg_dqt.py` | parsea el DQT de las 1.863 imágenes, estima calidad IJG | 50 s | `jpeg_quality.csv` (por imagen) + resúmenes |
| `note_probe.py` | detecta la nota manuscrita y clasifica por el recorte de la nota | 2:05 | `note_boxes.csv`, `note_probe.*` |
| `note_cnn.py` | el mismo probe con ResNet18-ImageNet a 224 px (GPU) | 5:18 (1 L4) | `note_cnn.csv/.md` |
| `zero_pixel_probe.py` | clasificador sin píxeles de hoja: metadatos / estadísticas / ambos × aleatorio y LOCO | 0:55 | `zero_pixel.csv/.md`, `zero_pixel_per_class.csv` |
| `leaf_background_probe.py` | protocolo hoja-sola / fondo-solo (proxy Molhi 2611.00049) | 2:58 | `leaf_background.csv/.md`, `segmentation_stats.csv` |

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

### 3.3 Nota manuscrita (medida, C1-d)

La nota es **crema pálido (R≈G≈205, B≈150)**, no amarillo saturado: un detector de
amarillo saturado falla en ~la mitad de las imágenes. Con la regla crema
(`cream_mask`) se detecta en **1.711 de 1.863 imágenes (91,8 %; M 100 %, C 88 %)**.
Las cajas de `note_boxes.csv` están en el frame de 768 px del lado largo.

La fuga de etiqueta, medida con dos clasificadores que **no ven un solo píxel de hoja**:

| Clasificador de la nota sola | accuracy | macro-recall | azar |
|---|---:|---:|---:|
| proxy CPU (40×40 gris + 32×32 bordes, logística) | 84,5 % | 67,3 % | 9,1 % |
| CNN ResNet18-ImageNet (224 px, 8 épocas, 5 folds) | **86,7 %** | 67,7 % (macro F1) | 9,1 % |

Las clases que se leen peor en la nota son las de deficiencia (N 0,33, Mn 0,21,
Fe 0,45, Mg 0,61): el texto es más ambiguo, no que falte la nota.

### 3.4 Hoja vs fondo (C1-e, medido)

Máscara de color como proxy (cota inferior para SAM). Mismo modelo en las tres
condiciones (grayscale 32×32 + histograma 8³ + histograma de gradiente, LinearSVC):

| Condición | accuracy | macro F1 | balanced acc |
|---|---:|---:|---:|
| full | 0,894 | 0,764 | 0,759 |
| leaf_only | 0,741 | 0,602 | 0,623 |
| **bg_only** | **0,870** | 0,714 | 0,714 |

**Quitar la hoja cuesta 2,4 puntos; quitar el fondo cuesta 15,3.** La hoja ocupa de
media el **4,8 % del frame** (mediana 3,7 %, máx 29,8 %): el clasificador está leyendo
el escenario, no el síntoma. Es la contribución más fuerte de la auditoría.

### 3.5 Sin píxeles de hoja (C1-c, medido)

HistGradientBoosting, 150 iteraciones, 5-fold aleatorio vs leave-one-campaign-out
(LOCO). Azar 9,1 %, clase mayoritaria 25,0 %.

| Predictor | random 5-fold | LOCO |
|---|---:|---:|
| A metadatos (campaña, dispositivo, finca, sector) | 0,659 | 0,144 |
| B estadísticas (luminancia, nitidez, ancho, Q JPEG) | 0,483 | 0,050 |
| C A+B | 0,666 | 0,113 |

Lectura: el atajo **existe pero no viaja**. Con split aleatorio el 67 % de la etiqueta
se explica sin mirar la hoja; al sacar una campaña entera cae al 11-14 %, casi azar.
La excepción es RedMite (100 % F2, 93 % dispositivo C), cuya recall LOCO con
metadatos es 0,83: es un artefacto de una sola celda, no una señal agronómica.

### 3.6 Ejecución en el clúster (lanzado y completado, 2026-11-10)

Un job por análisis, un directorio por proyecto (`/slurm/home/adriancr/
lemon-leaf-disease-generation`), logs en `logs/` dentro del propio proyecto.

| Job | Fichero | Pedido | Real | MaxRSS |
|---|---|---|---:|---:|
| 34929 lld-zeropx | `jobs/zero_pixel.sbatch` | 2 CPU, 1 GB, 15 min | 0:55 | — |
| 34930 lld-noteprobe | `jobs/note_probe.sbatch` | 2 CPU, 1 GB, 12 min | 2:05 | — |
| 34931 lld-leafbg | `jobs/leaf_background.sbatch` | 2 CPU, 1 GB, 15 min | 2:58 | — |
| 34932 lld-notecnn | `jobs/note_cnn.sbatch` | 2 CPU, 6 GB, 1 L4, 20 min | 5:18 | **15,4 GB** |

Coste total ~0,4 billing-h de 10.000. Todos `COMPLETED`, pre-vuelo sin avisos.

- Intérprete: `~/envs/jupyter-gpu/bin/python` (3.12, numpy 2.5.3, pandas 3.0.6,
  sklearn 1.9.1, pillow 12.3.0, torch 2.14.1+cu130).
- `jobs/common_prelude.sh`: `PYTHONPATH=src/audit`, hilos OMP/MKL, y aborta si no hay
  intérprete o datos.
- `jobs/note_cnn.sbatch` lleva `--dependency=afterok:<note_probe>` porque lee el
  `note_boxes.csv` completo. Al relanzarlo hay que actualizar el ID.
- **La medida en el login engaña**: allí note_probe daba 0,214 s/imagen y en el nodo
  tarda la mitad; los `--time` van sobrados por eso.

```bash
./srsync.sh push
./srsync.sh remote 'bash jobs/submit_all.sh'
./srsync.sh status && ./srsync.sh logs 4
./srsync.sh pull                     # trae results/tables y logs/
```

### 3.7 Informe e intervalos de confianza (hecho)

- `results/audit_report.md` — borrador completo de la sección "LLD + auditoría": las cinco
  tablas con IC, la lectura de cada una, las cinco implicaciones para el diseño del paper,
  las limitaciones y la tabla de reproducibilidad de los jobs.
- `src/audit/bootstrap_ci.py` — bootstrap de 2.000 remuestreos **de imágenes** para
  cobertura + entropía y para accuracy/macro-F1/balanced-acc de los cuatro probes.
  Salidas: `ci.csv`, `ci.md`, `coverage_ci.csv`, `metrics_ci.csv`.
- Los cuatro probes vuelcan ahora predicción por imagen (`zero_pixel_preds.csv`,
  `note_probe_preds.csv`, `note_cnn_preds.csv`, `leaf_background_preds.csv`); segunda tanda
  de jobs (34952-34957) solo para eso. Los estimadores puntuales salieron **idénticos** a la
  primera tanda salvo `note_cnn` (0,867 -> 0,870, cuDNN no determinista).
- §5.6 del documento de revisión corregido con las calidades JPEG medidas (Q95 M, Q100 C).

### 3.8 Máscaras SAM y generación (hecho, 2026-11-10)

- **`src/audit/leaf_mask_sam.py`** (job 35227): SAM 2.1 hiera-tiny sobre el frame de 768 px,
  generador automático y selección por croma (sin umbrales de verde) + exclusión de nota y
  de bordes. **1.863/1.863 máscaras** en `masks/leaf/`, 2,4 % por fallback al color, IoU
  mediana 0,947 con el heurístico. `results/tables/leaf_mask_sam.csv`.
- **`leaf_background_probe.py --masks --tag _sam`** (job 35236): con SAM, `full` 0,894,
  `leaf_only` **0,714 [0,693-0,734]**, `bg_only` **0,866 [0,850-0,881]**. Quitar la hoja
  cuesta 18 puntos y quitar el fondo 2,8: la máscara de color infravaloraba el sesgo.
- **`src/gen/prepare_gen_dataset.py`** (job 35237): recortes de hoja 1024 px sin nota +
  captions con atributos. `gen/data/lld_all` (1.855), `gen/data/lld_cotonet` (224),
  `gen/data/lld_thrips` (~316).
- **Generación**: stack instalado en `~/envs/jupyter-gpu` (diffusers 0.42.1, peft 0.21.2,
  transformers 5.22.2, accelerate 1.15) y SDXL base 1.0 en `~/models/sdxl`. Entrenador
  propio `src/gen/train_lora_sdxl.py` validado con una prueba de humo (20 pasos, 1,9 s/paso
  en H100). LoRA de Cotonet (job 35244) y de Thrips (35245) lanzados; muestreo con
  re-codificación JPEG por dispositivo en `src/gen/sample_lora.py` (jobs 35246/35247).
- SAM 2 viene de `~/src/sam2` (instalado editable; no dejar la copia en `/tmp`, se borra).
- **Sección LaTeX para el paper** (repo `Conference-Lemon-imagen-generation`):
  `sections/lld_audit.tex` con cuatro tablas (cobertura, cero-píxeles, hoja/fondo, síntesis),
  incluida desde `main.tex` antes de `Experimental Setup`, y seis entradas nuevas en
  `references.bib` (SDXL, LoRA, SAM 2, ResNet, long-tail survey, protocolo hoja/fondo).
  **No compilado**: no hay LaTeX en el contenedor ni en el clúster; se compila en Overleaf.
- **`src/gen/eval_synthetic.py`** (jobs `lld-evalsyn`): el experimento que decide el paper.
  Protocolos `random5` y `loco` (Cotonet sólo vive en C5, así que en 4 de 5 folds LOCO no
  hay Cotonet real en train: el sintético es la única fuente), ratios 0/0,25/0,5/1/2/4 y N
  semillas, ResNet18-ImageNet 224 px 6 épocas. Métricas: accuracy, macro-F1 sobre las
  clases presentes en test y recall de la clase objetivo.
- Resultados de la tanda: LoRA Cotonet 1000 pasos en **39 min** (2,34 s/paso), LoRA Thrips
  1000 pasos en **17 min** (0,93 s/paso); muestreo Thrips 634 imágenes (PNG + JPEG Q100/Q95),
  Cotonet 448. Inspección visual de una muestra: hoja plausible pero con artefactos de
  difusión (las "cicatrices plateadas" de Thrips salen como gotas de aluminio), señal de que
  con 317 recortes y 1000 pasos el LoRA todavía no da fidelidad fotográfica.
- Evaluación del sintético: `src/gen/eval_synthetic.py` validado con un job de humo (Thrips,
  1 fold, 3 épocas: acc 0,965 → 0,973, macro-F1 0,822 → 0,855 con 253 sintéticas). Barrido
  completo de Cotonet encolado en **35256 (LOCO, ratios 0/0,5/1/2 × 3 semillas)** y
  **35257 (5-fold aleatorio, ratios 0/1 × 3 semillas)**.
- **Condición "nota enmascarada" (35281, `src/audit/note_masked_probe.py`):** con la nota
  tapada en blanco la accuracy **no baja** (0,894 -> 0,898 aleatorio; 0,145 -> 0,169 LOCO).
  La nota es decodificable pero no necesaria: el fondo la sustituye. Enmascararla es
  obligatorio para el generador, no es una mitigación del confundidor.
- **Baseline no generativo (35286):** `src/gen/make_copypaste.py` pega hojas reales de
  Cotonet (con su máscara SAM, escaladas y con jitter de color) sobre fondos de C1-C4
  —donantes sin la campaña de test— y produce 448 imágenes. Es el contrafactual del
  difusión: si copiar-pegar rinde igual, el generador no aporta. Evaluación en 35290/35291.
- **Segunda tanda de generación (35276-35279):** LoRA y muestreo sobre **encuadre completo**
  (`gen/data/lld_frames*`, nota tapada en blanco) para que el sintético sea una escena como
  las reales; la evaluación compara real vs generativo vs copiar-pegar en el mismo encuadre.
> **RESUELTO (2026-11-12):** las cifras de difusión/inpainting de §3.8, §3.9 y §3.11 se
> muestrearon con SDXL base (LoRA no aplicado) y son **inválidas**. Las válidas están en §3.12.

- **Resultado principal de síntesis (35256-35308).** ResNet18 224 px, 6 épocas, 3 semillas,
  real y sintético en el mismo encuadre. En **LOCO C5** (único fold con Cotonet en test):

  | arma | acc | macro-F1 | recall Cotonet |
  | :--- | ---: | ---: | ---: |
  | sólo real | 0,141 | 0,346 | 0,000 |
  | + difusión (encuadre completo, r=1) | 0,066 | 0,201 | 0,000 |
  | + difusión (recortes, r=1) | 0,316 | 0,487 | 0,000 |
  | **+ inpainting sobre fondo real (r=1)** | **0,611** | **0,498** | **0,868** (prec. 0,886) |
  | **+ copiar-pegar hojas reales (r=1)** | **0,713** | **0,508** | **0,973** (prec. 0,822) |

  En 5-fold aleatorio ninguna arma aporta (0,91-0,96 en todas): la tarea está saturada.
  Conclusión: la brecha de cobertura es rellenable, pero **este generador no la rellena y
  copiar-pegar sí**. Pendiente: subir el generador (más pasos, inpainting de lesión,
  frames con el fondo real) hasta que compita con copiar-pegar; si no compite, el paper se
  sostiene igual (la auditoría es la contribución) pero cambia la tesis de la sección 6.
- Tanda de generación: 35244 LoRA Cotonet (1000 pasos, ~2,4 s/paso), 35245 LoRA Thrips
  (0,93 s/paso), 35246/35247 muestreo (PNG + JPEG Q100/Q95), 35248 eval de humo (Thrips,
  1 fold, 3 épocas) para validar `eval_synthetic.py` antes del barrido completo.


### 3.9 Tanda 3k y dosis-respuesta (2026-11-11, parcial)

- **3.000 pasos no arreglan la difusión.** LoRA de encuadre completo a 3k pasos (35355),
  muestreo (35554) y evaluación (35555): en LOCO C5, acc **0,068 ± 0,040** y recall de
  Cotonet **0,000 ± 0,000**, idéntico a 1k pasos (0,066 / 0,000). El problema no es el
  número de pasos: el modelo aprende el escenario y no el síntoma.
- **Dosis-respuesta completa en Cotonet** (`dose_copypaste_cotonet.csv`,
  `dose_inpaint_cotonet.csv`: 5 folds × 6 ratios × 3 semillas, LOCO, 3 semillas):

  | arma | r=0 | r=0,25 | r=0,5 | r=1 | r=2 | r=4 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | copiar-pegar (recall Cotonet) | 0,000 | **0,876** | **0,984** | 0,973 | 0,973 | 0,973 |
  | inpainting (recall Cotonet) | 0,000 | 0,582 | 0,828 | **0,868** | 0,868 | 0,868 |
  | difusión recortes (recall Cotonet) | 0,000 | – | 0,000 | 0,000 | 0,000 | – |

  Ambas armas saturan porque **el pool sintético es de 448 imágenes** y `n_synth` se recorta
  (`r=1 -> 448`, `r=2 -> 448`): a partir de r=1 es el mismo entrenamiento repetido. La
  dosis útil es **r≈0,5**, no r=1.
- **El sintético resta cuando la clase ya está en el train.** En los folds C1-C4 el test no
  tiene Cotonet y el train sí (C5 entero): añadir 448 copiar-pegar baja la accuracy de
  0,517 a 0,075 en C2 y de 0,335 a 0,026 en C3. Con 225 imágenes de una sola celda, el
  sintético se come la señal de las demás clases.
- **Armas nuevas en el código** (`--arm repeat|mixup`, y `--synth-per-fold` para usar un
  directorio de sintéticas distinto por fold, sin fuga): implementadas y probadas con un job
  de humo, **no ejecutadas en barrido** (se canceló el 2026-11-11 por coste).
- **Copiar-pegar sin fuga (evaluado en 35754, ver §3.11)**: `gen/samples/copypaste_<Clase>_nocamp<C>/png`
  para LeafMiner (C1-C5) y Aphid (C1-C3), con hojas y fondos donantes fuera de la campaña de
  test (`make_copypaste.py --strict`). En Cotonet esto es **imposible** (sólo existe en C5):
  su copiar-pegar global es una **cota superior con fuga de test** y así hay que declararlo.
- `src/gen/summarise_synth.py` agrega todos los barridos en `results/tables/synth_dose.csv`,
  `synth_dose.md` y `results/synth_eval_summary.csv` (el anterior estaba roto: una semilla,
  una arma, sin sd).

### 3.10 Coste real y dimensionado (medido)

`results/resources_profile.md`. Resumen: en una L4 la GPU está **parada el 69 % del tiempo**,
VRAM pico 9,9 GB de 23, RAM 2,8 GB, throughput 732 img/s con bs 64. El coste no es la GPU,
es la carga de datos: decodificar los 1.863 JPEG cuesta **155 s por job**, y se repetía en
cada uno. Ahora se cachea a `gen/cache/lld224/real_frames.npz` (280 MB) y cada job arranca
en 2 s. `--bs 64`, `--mem 8G`, 4 CPU, **gpuMin/L4** (billing 17/h) en vez de gpuUltra/H100
(billing 41/h con 8 CPU y 32 GB), que es lo que se usó por inercia.


### 3.11 Barrido completo con 10 semillas (2026-11-11, cerrado)

52 + 5 tareas de job array en `gpuMin` (L4), repartidas por fold; 1.852 filas en
`results/tables/synth_dose.csv`, resumen en `synth_dose.md` y `results/synth_eval_summary.csv`.
Semillas 42-51. Cada tarea escribe su propio `dose_<arma>_<clase>_<fold>.csv`.

**Cotonet, LOCO C5 (único fold con Cotonet en test), r=1, media ± sd de 10 semillas:**

| arma | accuracy | macro-F1 | recall Cotonet |
| :--- | ---: | ---: | ---: |
| sólo real (r=0) | 0,157 ± 0,074 | 0,374 ± 0,080 | 0,000 |
| difusión, encuadre completo | 0,108 ± 0,059 | 0,300 ± 0,056 | 0,000 |
| difusión, encuadre 3k pasos | 0,102 ± 0,046 | 0,303 ± 0,092 | 0,000 |
| difusión, recortes (reales en frame) | 0,109 ± 0,058 | 0,294 ± 0,117 | 0,000 |
| difusión, recortes + reales recortados | 0,294 ± 0,029 | 0,514 ± 0,048 | 0,001 ± 0,003 |
| inpainting sobre fondo real | 0,601 ± 0,083 | 0,526 ± 0,112 | 0,844 ± 0,105 |
| copiar-pegar hojas reales | 0,699 ± 0,071 | 0,528 ± 0,079 | 0,949 ± 0,077 |

> **SUPERADO por §3.12:** las filas de difusión e inpainting de esta tabla son SDXL base
> (inválidas). Copiar-pegar y "sólo real" siguen valiendo.

La difusión **no rellena la celda vacía en ninguna de sus cuatro variantes**: recall 0,000 y
accuracy por debajo del modelo sin sintético. Ni más pasos (3k), ni el encuadre completo, ni
medirla en su propio dominio (reales recortados, acc 0,294) cambian el recall. Inpainting y
copiar-pegar, que inyectan hoja real, sí. Las cifras de esta tabla sustituyen a las de
§3.8/§3.9 (1-3 semillas): mandan éstas.

**Dosis:** con 10 semillas la curva es monótona y el codo está en r=0,5 —copiar-pegar
0,844 (r=0,25) → 0,951 (r=0,5) → 0,949 (r=1); inpainting 0,567 → 0,842 → 0,844. A partir de
r=1 satura porque el pool son 448 imágenes.

**Clases de la cola, LOCO, r=1 (recall de la clase objetivo):**

| clase | sólo real | copiar-pegar | remuestreo real | mixup |
| :--- | ---: | ---: | ---: | ---: |
| LeafMiner (5 folds) | 0,461 | **0,628** | 0,470 | 0,338 |
| Aphid (3 folds) | 0,306 | **0,684** | 0,338 | 0,287 |

En las dos clases con presencia multi-campaña el sintético **sí viaja** (a diferencia de
Cotonet, confinado a C5), pero sólo cuando es copia de hoja real; el remuestreo de reales y
mixup no aportan, y mixup es peor que no hacer nada.

**Aleatorio vs LOCO:** en 5-fold aleatorio las tres armas dan 0,958-0,960 con y sin sintético.
La tarea está saturada y el protocolo de la literatura no puede distinguir nada.

**Coste del precio de inyectar una clase que el test no tiene:** en los folds C1-C4 el test no
contiene Cotonet, así que añadir 448 sintéticas de Cotonet baja la accuracy del resto (C3:
0,337 -> 0,034; C2: 0,526 -> 0,103). No es un defecto del sintético: es el precio de entrenar
una clase ausente del test, y hay que declararlo así.

**Recursos (50 informes de `jobs/gpu_monitor.sh`):** utilización de GPU mediana **100 %**
(mínimo 99 %) y VRAM pico 4,7 GB de 23 GB por tarea. El rediseño (caché a 224 px + una tarea
que encadena decenas de entrenamientos) convierte el 69 % de tiempo ocioso del primer
perfilado en saturación útil: la GPU ya no espera a que se decodifiquen JPEG.

### 3.12 Síntesis definitiva: LoRA cargado de verdad (re-muestreo 35799, re-evaluación 35802; 2026-11-12)

Sustituye a todas las tablas de síntesis anteriores de este informe en lo que toca a las armas
de difusión e inpainting. Fuente: `results/tables/controls.md` (`src/gen/control_analysis.py`,
predicciones por imagen de las 10 semillas) y `results/tables/sweep_eval.md`
(`src/gen/eval_sweep.py`). Los CSV de difusión de los folds C1-C4 y el control de inpainting
viejo (muestreados con SDXL base) están apartados en `results/tables/invalid_sdxl_base/` y
`results/preds/invalid_sdxl_base/`; no entran en ninguna conclusión.

LOCO C5, r=1, media ± sd de 10 semillas. Test C5 = 363 imágenes (225 Cotonet, 122 Thrips,
7 Healthy, 6 LeafMiner, 2 Fe, 1 N): **predecir siempre Cotonet da accuracy 0,620 y recall 1**,
así que se reportan precisión y falsas alarmas (FA = fracción de las 138 no-Cotonet predichas
como Cotonet).

| arma | recall | precisión | FA | balanced acc |
| :--- | ---: | ---: | ---: | ---: |
| sólo real (r=0) | 0,000 | — | 0,000 | 0,520 ± 0,075 |
| LoRA encuadre completo | 1,000 ± 0,000 | 0,633 ± 0,010 | 0,945 | 0,503 ± 0,046 |
| LoRA encuadre 3k pasos | 1,000 ± 0,000 | 0,642 ± 0,015 | 0,911 | 0,501 ± 0,057 |
| LoRA inpainting | 0,960 ± 0,070 | 0,757 ± 0,073 | 0,528 | 0,529 ± 0,039 |
| copiar-pegar | 0,951 ± 0,069 | 0,830 ± 0,045 | 0,327 | 0,525 ± 0,082 |
| control clase equivocada (hojas de Thrips) | 0,662 ± 0,134 | 0,649 ± 0,050 | 0,581 | 0,521 ± 0,058 |
| LoRA recortes de hoja | 0,568 ± 0,266 | **0,960 ± 0,036** | **0,054** | 0,548 ± 0,094 |
| LoRA recortes, test recortado | 0,700 ± 0,177 | 0,920 ± 0,060 | 0,117 | **0,757 ± 0,091** (base 0,622) |

Lectura:
1. Todas las armas suben el recall (10/10 semillas, Wilcoxon-Holm p=0,012), pero el recall
   solo engaña. La difusión de encuadre completo llega a recall 1 marcando como Cotonet el
   94,5 % de las no-Cotonet de C5 (98 % de los Thrips): aprende "escena C5 → Cotonet", que es
   el atajo de adquisición. Una muestra no seleccionada regenera además una nota con el nombre
   de la clase en espejo junto al parche blanco del enmascarado.
2. El control de clase equivocada (sin lesión de Cotonet) alcanza recall 0,662: unos dos
   tercios del recall de copiar-pegar se obtienen pegando cualquier hoja de C5.
3. Sólo la difusión de recortes de hoja aprende una señal precisa (precisión 0,96, FA 5,4 %),
   con recall bajo e inestable entre semillas (0,16-0,90).
4. **Fuga declarada:** Cotonet sólo existe en C5, así que todos sus generadores (LoRA,
   inpainting, donantes de copiar-pegar) salen de las imágenes del fold de test: es una cota
   superior. La evidencia sin fuga es la cola (LeafMiner 0,459 → 0,628, Aphid 0,316 → 0,684
   con copiar-pegar `--strict`; remuestreo n.s.; mixup empeora LeafMiner).

Paper: `sections/synthesis.tex` y `sections/discussion.tex` del repo
`Conference-Lemon-imagen-generation`, figura `dose_tail.pdf` (panel a: recall frente a FA).

## 4. Pendiente inmediato (actualizado 2026-11-12)

Hecho el 2026-11-12: resultados v2 traídos y re-agregados, armas inválidas apartadas,
`control_analysis.py` y `eval_sweep.py` re-ejecutados, figuras regeneradas (panel a de
`dose_tail` = recall frente a falsas alarmas), secciones `abstract`, `synthesis` y `discussion`
escritas, fuga de Cotonet declarada, paper compilado con Docker (6 páginas, sin referencias
rotas). Copiar-pegar sin fuga de LeafMiner/Aphid y las armas repeat/mixup ya estaban evaluados
(35754); la nota de §3.9 que decía lo contrario era antigua.

1. **Decidir venue y fecha** (§6). Único bloqueante.
2. Revisión de coautores y autoría (TODO en `main.tex`).
3. Opcional: cuantificar la nota regenerada por el LoRA de encuadre (detector de nota sobre
   las 450 muestras v2) y difusión de recortes con más semillas/pasos (recall inestable).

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
- **`srsync.sh push --delete` borró las salidas del clúster** (se perdieron los CSV de
  la primera tanda, 10:49). Ya están en `PROTECT` todos los patrones de
  `results/tables/`; al añadir un probe nuevo, añade su salida a `PROTECT` **antes**
  de lanzarlo. Los `logs/*.out` no se tocan.
- **El wrapper de preflight del clúster define variables en el entorno del job.** Un
  `OUT=${OUT:-...}` en el `.sbatch` recogió el texto del informe del wrapper y el CSV se
  intentó escribir en `ants-preflight: .../`. Todas las variables de los `.sbatch`
  parametrizados llevan prefijo `LLD_`; si un job muere con "non-existent directory" y el
  path empieza por `ants-preflight`, es esto.
- **El GRES se llama `gpu:nvidia_l4:1`**, no `gpu:l4:1`: con el segundo, Slurm responde
  "Requested node configuration is not available" (verificado con `scontrol show node`).
- **`trap 'kill $PID' EXIT` sin `|| true` marca el job FAILED** cuando el proceso ya murió
  (el trap hereda el exit code del `kill`). Los jobs 35713/35714 salieron FAILED con todo
  hecho por esto.
- **`np.savez` con un array de `object` (los `image_id` de pandas) no se puede releer con
  `allow_pickle=False`.** Se guardan los ids como un único string unido por `|`.
- **El `--mem` del job GPU se quedó corto y no murió**: pedí 6 GB y `MaxRSS` fue
  15,4 GB (temporales float32 de numpy + contexto CUDA). Slurm no lo mató. Con
  ResNet18 a 224 px, pedir 16 GB o normalizar in-place antes de pasarlo a torch.
