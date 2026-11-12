# Auditoría del confundidor de adquisición en LLD

Borrador de la sección "LLD + auditoría" del paper. Todo lo que sigue está calculado
sobre las 1.863 imágenes reales del dataset; cada tabla indica el script y la salida de
la que sale. Las cifras y los IC son reproducibles con los `.sbatch` de `jobs/`.

Pregunta: **¿el desbalance de LLD es un problema de conteo por clase o de cobertura de
atributos de adquisición?** La auditoría responde que lo segundo, y algo más incómodo:
buena parte de la señal que un clasificador usa en LLD no está en la hoja.

## Datos y método

- 1.863 imágenes JPEG, 11 clases, 2 dispositivos (Sony RX100 VII = C, Google Pixel 9 = M),
  5 campañas de campo, 2 fincas, 5 sectores. Metadatos de 32 columnas.
- Unidad de remuestreo de todos los IC: **la imagen**, no la celda (2.000 remuestreos
  bootstrap, percentiles 2,5-97,5). Con validación cruzada cada imagen recibe exactamente
  una predicción out-of-fold, así que el IC de accuracy es el de una proporción.
- Cinco pruebas, todas ejecutables sin GPU salvo la cuarta, todas en el clúster ANTS:
  cobertura, tabla de cuantización JPEG, predictores sin píxeles de hoja, nota manuscrita
  (proxy y CNN) y protocolo hoja-sola / fondo-solo.

## Tabla 1 — Cobertura de atributos (`coverage.py`, `coverage_ci.csv`)

Sólo existen **12 celdas** (campaña × dispositivo × finca × sector) para 1.863 imágenes.

| Clase | n | celdas /12 | cobertura % [IC 95 %] | H(campaña) [IC 95 %] |
| :--- | ---: | ---: | :--- | :--- |
| Healthy | 466 | 4 | 33,3 [25,0-33,3] | 0,443 [0,400-0,479] |
| Thrips | 317 | 5 | 41,7 [41,7-41,7] | 0,878 [0,837-0,909] |
| RedMite | 251 | 4 | 33,3 [33,3-33,3] | 0,391 [0,323-0,450] |
| **Cotonet** | 225 | **1** | **8,3 [8,3-8,3]** | **0,000 [0,000-0,000]** |
| Aphid | 131 | 4 | 33,3 [25,0-33,3] | 0,484 [0,407-0,545] |
| Mg | 128 | 3 | 25,0 [25,0-25,0] | 0,086 [0,028-0,145] |
| Fe | 115 | 5 | 41,7 [33,3-41,7] | 0,627 [0,537-0,692] |
| LeafMiner | 104 | 5 | 41,7 [41,7-41,7] | 0,775 [0,665-0,849] |
| N | 74 | 5 | 41,7 [33,3-41,7] | 0,459 [0,313-0,572] |
| Mn | 47 | 4 | 33,3 [33,3-33,3] | 0,580 [0,465-0,646] |
| Zn | 5 | 2 | 16,7 [8,3-16,7] | 0,418 [-0,000-0,418] |

Dos clases concentran el problema: **Cotonet** está en una sola celda (100 % en C5/F1/C/S2)
y **Mg** en 3, con el 97 % en la campaña C4 y el 97 % en el dispositivo C. RedMite es el
caso extremo de cruce: 100 % en la finca F2 y 93 % en el dispositivo C.

Los IC están en el límite superior para la cobertura de varias clases (25-33,3): con
remuestreo de 131-466 imágenes, perder la única imagen de una celda rara es frecuente, así
que la cobertura real de la población es tan buena como la observada o peor. Eso refuerza
la conclusión, no la debilita.

## Tabla 2 — La calidad JPEG es una función del dispositivo (`jpeg_dqt.py`)

| Dispositivo | n | q_luma | paso DC | tablas distintas |
| :--- | ---: | ---: | ---: | ---: |
| C — Sony RX100 VII | 1.268 | 100 | 1 | 1 |
| M — Google Pixel 9 | 595 | 95 | 3 | 1 |

Un byte del fichero revela el dispositivo, y el dispositivo está confundido con la clase
(Cotonet 225/225 Sony; Healthy 323/466 Pixel). Esto **corrige** la tabla de §5.6 del
documento de revisión, que daba Q79 (DC 6,8) para M y Q97 para C a partir de 6 imágenes;
el valor correcto sale de parsear el DQT de las 1.863. Consecuencia para el generador: el
sintético que imite a M se re-codifica a **Q95**, el que imite a C a **Q100**.

## Tabla 3 — Cuánta etiqueta queda sin ver un solo píxel de hoja (`zero_pixel_probe.py`)

HistGradientBoosting sobre atributos de adquisición y/o estadísticas globales de imagen.
Azar 9,1 %, clase mayoritaria 25,0 %.

| Predictor | split aleatorio 5-fold | leave-one-campaign-out |
| :--- | :--- | :--- |
| A — metadatos (campaña, dispositivo, finca, sector) | 0,659 [0,635-0,681] | 0,144 [0,129-0,160] |
| B — estadísticas (luminancia, nitidez, ancho, Q JPEG) | 0,483 [0,459-0,505] | 0,050 [0,040-0,060] |
| C — A + B | **0,666 [0,645-0,687]** | 0,113 [0,099-0,127] |

**El atajo existe, pero no viaja.** Con el split aleatorio que usa la literatura, dos
tercios de la etiqueta se predicen sin mirar la hoja; al dejar fuera una campaña entera, el
predictor cae a 11-14 %, casi azar. La única excepción es RedMite, con recall LOCO 0,83
usando metadatos: es un artefacto de una sola celda (100 % F2, 93 % dispositivo C), no una
señal agronómica.

Consecuencia metodológica: **cualquier número de LLD obtenido con split aleatorio está
inflado**, y la fracción inflada es justo la que un generador de datos sintéticos no puede
arreglar si genera dentro de las mismas celdas.

## Tabla 4 — La nota manuscrita es una fuga literal de etiqueta (`note_probe.py`, `note_cnn.py`)

La nota es crema pálido (R≈G≈205, B≈150), no amarillo saturado. Detectada en **1.711 de
1.863 imágenes (91,8 %; dispositivo M 100 %, C 88 %)**; las cajas están en
`note_boxes.csv` (frame de 768 px del lado largo).

Clasificadores entrenados **sólo con el recorte de la nota**, sin ver la hoja:

| Clasificador de la nota | accuracy [IC 95 %] | macro-F1 | balanced acc | n |
| :--- | :--- | :--- | :--- | ---: |
| proxy CPU (40×40 gris + 32×32 bordes, logística) | 0,845 [0,828-0,861] | 0,669 | 0,673 | 1.711 |
| ResNet18-ImageNet 224 px, 8 épocas, 5 folds (L4) | **0,870 [0,854-0,887]** | 0,683 | 0,683 | 1.711 |

Se leen peor las deficiencias (N 0,33, Mn 0,21, Fe 0,45, Mg 0,61) porque el texto es más
ambiguo, no porque falte la nota. Con la nota presente, un modelo sin acceso a la hoja
acierta 6 de cada 7 imágenes: cualquier resultado de clasificación en LLD tiene que
reportarse también con la nota enmascarada, y el generador no puede heredarla.

## Tabla 5 — El clasificador mira el escenario, no la hoja (`leaf_background_probe.py`)

Mismo modelo (32×32 gris + histograma 8³ + histograma de gradiente, LinearSVC) en tres
condiciones, con **dos segmentaciones**: el heurístico de color y **SAM 2.1** (hiera-tiny,
generador automático, selección por croma + exclusión de la nota, ver §6).

| Máscara | Condición | accuracy [IC 95 %] | macro-F1 | balanced acc |
| :--- | :--- | :--- | :--- | :--- |
| color | full | 0,894 [0,881-0,908] | 0,764 | 0,759 |
| color | leaf_only | 0,741 [0,721-0,761] | 0,602 | 0,623 |
| color | **bg_only** | **0,870 [0,855-0,885]** | 0,714 | 0,714 |
| SAM | full | 0,894 [0,880-0,908] | 0,764 | 0,759 |
| SAM | leaf_only | 0,714 [0,693-0,734] | 0,609 | 0,615 |
| SAM | **bg_only** | **0,866 [0,850-0,881]** | 0,696 | 0,696 |

**Con la segmentación buena el efecto es mayor, no menor.** Quitar la hoja cuesta
**18,0 puntos** (0,894 → 0,714) y quitar el fondo cuesta **2,8** (0,894 → 0,866). La
máscara de color infravaloraba el sesgo porque dejaba dentro del "fondo" la parte de hoja
que no es verde (lesión parda, clorosis): con SAM esa parte pasa a la condición
`leaf_only` y el fondo queda más limpio, así que la etiqueta se lee peor sin la hoja y algo
peor sin el fondo.

La hoja ocupa de media el **5,5 % del frame [medido con SAM; 4,8 % con la máscara de
color]** (mediana 4,4 %, máximo 29,4 %): en cuatro de cada cinco imágenes el objeto de
interés es una minoría de píxeles y el resto es papel, cuadrícula, iluminación y viñeteado.

## Qué implica esto para el diseño del paper

1. **La tesis se sostiene, matizada.** El confundidor de adquisición no es una hipótesis
   sobre el conteo: es medible, y sin píxeles de hoja se predice el 67 % de la etiqueta en
   distribución. Pero no transfiere entre campañas (11-14 % LOCO), así que el paper no
   puede vender "el atajo domina LLD" sin más: tiene que decir *dónde* domina (dentro de
   la distribución de adquisición) y *qué* lo rompe (campaña nueva).
2. **El test obligatorio es leave-one-campaign-out.** Un split aleatorio en este dataset
   premia al modelo que aprende la celda. Todos los baselines, el sintético y el real
   tienen que compararse en LOCO, no en 5-fold aleatorio.
3. **La generación tiene tres condiciones, no una.** (a) nota enmascarada en todo el
   dataset —si el sintético la hereda, aprende la fuga—; (b) re-codificación JPEG con el
   codificador del dispositivo objetivo (Q95 para M, Q100 para C); (c) el sintético tiene
   que rellenar **celdas vacías**, no repetir las pobladas, o el clasificador entrenado con
   él seguirá sin ver la campaña nueva.
4. **El fondo es el adversario real.** Con la hoja sola el mismo modelo baja 18 puntos y
   sin hoja apenas baja 3: la información discriminativa está fuera del espécimen.
   El inpainting de lesión sobre fondo real es la vía con más recorrido; generar hojas
   sobre fondo sintético arriesga aprender un escenario que no existe.
5. **Zn (n=5) y MN (n=47) no dan para tabla.** Recomendación: open-set / abstención y
   excluirlos de las tablas de generación, en lugar de reportar recalls de 0.

## Limitaciones

- La máscara de hoja con SAM se selecciona con un criterio de croma (la hoja es el objeto
  cromático; el papel y la cuadrícula son neutros) y cae al heurístico de color en el 2,4 %
  de las imágenes. La cota de color ya no hace falta: las dos segmentaciones dan la misma
  conclusión y SAM la refuerza.
- `note_cnn` varía ±0,3 puntos entre ejecuciones (cuDNN no determinista con
  `benchmark=True`); el proxy CPU es determinista.
- LOCO con 5 campañas son 5 folds: los IC de esa fila son anchos por construcción.
- La entropía está normalizada por el número de niveles observados, no por todos los
  posibles, así que "H=1" significa "reparto uniforme entre los niveles que existen".
- Los detectores de nota y de máscara no se han validado a ojo en más de 15 muestras
  aleatorias (15/15 con nota).

## Máscaras definitivas y arranque de la generación

**Máscaras (`leaf_mask_sam.py`, job 35227).** SAM 2.1 hiera-tiny, generador automático con
16 puntos por lado sobre el frame de 768 px (el mismo de `note_boxes.csv`, para que la caja
de la nota sea válida). Selección sin umbrales de verde: se descarta lo que toca el borde
(el papel lo toca), lo que es crema o brillante (nota, papel), lo que no es cromático
(fondo gris, cuadrícula, sombra) y lo que se solapa con la nota; de lo que queda, el de
mayor área. Resultado: **1.863/1.863 máscaras**, 2,4 % por fallback al color, IoU mediana
con el heurístico **0,947** y fracción de hoja mediana 0,044. Coste: 13 min 45 s en una GPU
(0,43 s/imagen).

**Dataset de generación (`prepare_gen_dataset.py`, job 35237).** Recorte a la caja de la
hoja con 12 % de margen, cuadrado, 1024 px, PNG (sin doble compresión). Las imágenes en que
la nota entra >5 % en el recorte se descartan (8 en todo el dataset, 1 en Cotonet).
Captions con la condición de atributos completa: síntoma + dispositivo + campaña + finca +
sector. Salidas: `gen/data/lld_all` (1.855 recortes), `gen/data/lld_cotonet` (224).

**Generación.** LoRA de SDXL por clase (`train_lora_sdxl.py`, entrenador propio con
diffusers+peft: UNet congelado, LoRA en las proyecciones de atención, bf16, pérdida
epsilon). Prueba de humo validada (20 pasos, 1,9 s/paso en H100). El muestreo
(`sample_lora.py`) escribe PNG y **JPEG re-codificado con la calidad del dispositivo
objetivo** (Q100 Sony / Q95 Pixel), que es la condición L0 del plan.

## Condición "nota enmascarada" (`note_masked_probe.py`)

Mismo modelo y mismos splits, con la nota visible y tapada en blanco:

| condición | 5-fold aleatorio | LOCO |
| :--- | ---: | ---: |
| nota visible | 0,894 | 0,145 |
| **nota tapada** | **0,896** | **0,158** |

La nota se tapa con caja crecida ∩ regla crema, dilatada 7 px: la caja de `note_boxes.csv`
subestima el papel (sale del pooling 5×5) y tapar sólo la caja deja fuera los bordes.

**Tapar la nota no baja la accuracy: la sube un poco.** Es el resultado que separa dos cosas
que se confunden fácilmente: la nota es *decodificable* (86,7 % con el recorte solo) pero el
clasificador **no la necesita**, porque el fondo y los metadatos llevan la misma información
de forma redundante. Consecuencia para el paper: enmascarar la nota es obligatorio para el
**generador** (que si no hereda la etiqueta literal), pero **no es una mitigación** del
confundidor de adquisición. Quien quiera romper el atajo tiene que atacar el escenario, no
la etiqueta manuscrita.

> **RESUELTO (2026-11-12):** las cifras de difusión e inpainting de las dos secciones de
> síntesis siguientes se muestrearon con SDXL base (`load_lora_weights` no aplicó el LoRA) y
> son **inválidas**; se conservan como histórico. Las válidas están en la sección final
> "Síntesis definitiva". Copiar-pegar y la auditoría no estaban afectados.

## [HISTÓRICO, difusión INVÁLIDA: SDXL base] Síntesis: difusión vs inpainting vs copiar-pegar

Cuatro formas de meter Cotonet en el entrenamiento cuando la clase no está en la campaña
de test. ResNet18 224 px, 6 épocas, 3 semillas, real y sintético en el mismo encuadre;
cifras del fold LOCO C5 (el único con Cotonet en test, n=225).

| arma | 5-fold (acc) | LOCO acc | macro-F1 | recall Cotonet | precision |
| :--- | ---: | ---: | ---: | ---: | ---: |
| sólo real | 0,959 | 0,141 | 0,346 | 0,000 | — |
| + LoRA SDXL, encuadre completo (r=1) | 0,958 | 0,066 | 0,201 | 0,000 | — |
| + LoRA SDXL, recortes de hoja (r=1) | 0,917 | 0,316 | 0,487 | 0,000 | — |
| **+ inpainting sobre fondo real (r=1)** | 0,955 | **0,611** | **0,498** | **0,868** | 0,886 |
| **+ copiar-pegar hojas reales (r=1)** | 0,957 | **0,713** | **0,508** | **0,973** | 0,822 |

Lectura:

1. En el split aleatorio **nada aporta nada** (0,91-0,96 en todas las armas): la tarea está
   saturada por el confundidor, como predice la Tabla 3.
2. La difusión **de escena completa no rescata la clase** (recall 0,000) y con r=1 empeora
   la accuracy del fold (0,141 → 0,066).
3. **Inpaintar la hoja sobre un fondo real sí la rescata** (0,868, precision 0,886): lo que
   faltaba no era la hoja, era el escenario — coherente con la Tabla 5, donde quitar el
   fondo cuesta 2,8 puntos y quitar la hoja 18.
4. **Copiar-pegar píxeles de lesión reales sigue ganando** (0,973).

Cautelas que van con el número: la inspección visual de los inpainting muestra una hoja
plausible **sin colonias algodonosas**, así que el 0,868 no se puede atribuir a la síntesis
de la lesión, sólo a la apariencia de hoja y al fondo real; y todas las armas heredan el
escenario de donantes reales de C1-C4, así que **ninguna crea un contexto de adquisición
nuevo**: rellenan el hueco de etiqueta, no la cobertura.

## Máscaras definitivas y arranque de la generación

**Máscaras (`leaf_mask_sam.py`, job 35227).** SAM 2.1 hiera-tiny, generador automático con
16 puntos por lado sobre el frame de 768 px (el mismo de `note_boxes.csv`, para que la caja
de la nota sea válida). Selección sin umbrales de verde: se descarta lo que toca el borde
(el papel lo toca), lo que es crema o brillante (nota, papel), lo que no es cromático
(fondo gris, cuadrícula, sombra) y lo que se solapa con la nota; de lo que queda, el de
mayor área. Resultado: **1.863/1.863 máscaras**, 2,4 % por fallback al color, IoU mediana
con el heurístico **0,947** y fracción de hoja mediana 0,044. Coste: 13 min 45 s en una GPU
(0,43 s/imagen).

**Dataset de generación (`prepare_gen_dataset.py`, job 35237).** Recorte a la caja de la
hoja con 12 % de margen, cuadrado, 1024 px, PNG (sin doble compresión). Las imágenes en que
la nota entra >5 % en el recorte se descartan (8 en todo el dataset, 1 en Cotonet).
Captions con la condición de atributos completa: síntoma + dispositivo + campaña + finca +
sector. Salidas: `gen/data/lld_all` (1.855 recortes), `gen/data/lld_cotonet` (224).

**Generación.** LoRA de SDXL por clase (`train_lora_sdxl.py`, entrenador propio con
diffusers+peft: UNet congelado, LoRA en las proyecciones de atención, bf16, pérdida
epsilon). Prueba de humo validada (20 pasos, 1,9 s/paso en H100). El muestreo
(`sample_lora.py`) escribe PNG y **JPEG re-codificado con la calidad del dispositivo
objetivo** (Q100 Sony / Q95 Pixel), que es la condición L0 del plan.

## Condición "nota enmascarada" (`note_masked_probe.py`)

Mismo modelo y mismos splits, con la nota visible y tapada en blanco:

| condición | 5-fold aleatorio | LOCO |
| :--- | ---: | ---: |
| nota visible | 0,894 | 0,145 |
| **nota tapada** | **0,896** | **0,158** |

La nota se tapa con caja crecida ∩ regla crema, dilatada 7 px: la caja de `note_boxes.csv`
subestima el papel (sale del pooling 5×5) y tapar sólo la caja deja fuera los bordes.

**Tapar la nota no baja la accuracy: la sube un poco.** Es el resultado que separa dos cosas
que se confunden fácilmente: la nota es *decodificable* (86,7 % con el recorte solo) pero el
clasificador **no la necesita**, porque el fondo y los metadatos llevan la misma información
de forma redundante. Consecuencia para el paper: enmascarar la nota es obligatorio para el
**generador** (que si no hereda la etiqueta literal), pero **no es una mitigación** del
confundidor de adquisición. Quien quiera romper el atajo tiene que atacar el escenario, no
la etiqueta manuscrita.

## [HISTÓRICO, difusión INVÁLIDA: SDXL base] Síntesis: difusión vs copiar-pegar

Tres formas de meter Cotonet en el entrenamiento cuando la clase no está en la campaña de
test. ResNet18 224 px, 6 épocas, 3 semillas, real y sintético en el mismo encuadre:

| arma | 5-fold aleatorio (acc) | LOCO C5: acc | macro-F1 | **recall Cotonet** |
| :--- | ---: | ---: | ---: | ---: |
| sólo real | 0,959 | 0,141 | 0,346 | **0,000** |
| + difusión SDXL, encuadre completo (r=1) | 0,958 | 0,066 | 0,201 | **0,000** |
| + difusión SDXL, recortes de hoja (r=1) | 0,917 | 0,316 | 0,487 | **0,000** |
| **+ copiar-pegar hojas reales (r=1)** | 0,957 | **0,713** | **0,508** | **0,973** |

Lectura, en tres frases:

1. En el split aleatorio **nada aporta nada** (todas las armas 0,91-0,96): la tarea está
   saturada por el confundidor de adquisición, exactamente lo que predice la Tabla 3.
2. En leave-one-campaign-out **la difusión no rescata la clase**: recall de Cotonet 0,000
   con y sin sintético, y con r=1 la accuracy del fold **empeora** (0,141 → 0,066). El
   sintético arrastra el clasificador hacia su propia distribución, que no es la de C5.
3. **Copiar-pegar hojas reales sí la rescata**: recall 0,973 y accuracy 0,713. La brecha de
   cobertura es rellenable — pero con píxeles de lesión reales recolocados, no con los que
   genera este LoRA.

Consecuencia para el paper: la contribución honesta no es "el sintético arregla la cola",
es **"la cobertura de atributos es lo que hay que arreglar, y un generador débil no la
arregla mientras copiar-pegar sí"**. El generador tiene que demostrar que supera a
copiar-pegar para justificarse; con 1.000 pasos de LoRA y 225 imágenes no lo hace.

Cautelas que hay que escribir con el número: copiar-pegar reutiliza píxeles reales (no crea
contenido nuevo, sólo contexto), el generador es todavía débil (artefactos visibles a ojo en
la inspección), y los donantes del collage salen de C1-C4, así que el fondo tampoco es nuevo.
En el 5-fold aleatorio los recortes rinden por debajo del encuadre completo porque el test
también va con recortes recortados: es el mismo dominio, pero con menos contexto.

## Reproducibilidad

| Job | Script | Pedido | Real |
| :--- | :--- | :--- | ---: |
| 34952 lld-zeropx | `zero_pixel_probe.py` | 2 CPU, 1 GB, 15 min | 0:55 |
| 34953 lld-noteprobe | `note_probe.py` | 2 CPU, 1 GB, 12 min | 2:05 |
| 34954 lld-leafbg | `leaf_background_probe.py` | 2 CPU, 1 GB, 15 min | 2:58 |
| 34957 lld-notecnn | `note_cnn.py` | 2 CPU, 16 GB, 1 L4, 20 min | 5:18 |
| 35227 lld-sammask | `leaf_mask_sam.py` | 4 CPU, 16 GB, 1 GPU, 45 min | 13:45 |
| 35236 lld-leafbgsam | `leaf_background_probe.py --masks` | 2 CPU, 4 GB, 20 min | 3:07 |
| 35237 lld-genprep | `prepare_gen_dataset.py` | 2 CPU, 6 GB, 30 min | 5:28 |
| 35244 lld-loracot | `train_lora_sdxl.py` | 8 CPU, 48 GB, 1 GPU, 2 h | 39:38 |
| 35245 lld-lorathr | `train_lora_sdxl.py` | 8 CPU, 48 GB, 1 GPU, 2 h | 17:00 |
| 35246/47 muestreo | `sample_lora.py` | 8 CPU, 48 GB, 1 GPU, 1 h | 27:52 / 21:56 |
| 35259/60 eval | `eval_synthetic.py` | 8 CPU, 32 GB, 1 GPU | 9:23 / 3:39 |

```bash
./srsync.sh push
./srsync.sh remote 'bash jobs/submit_all.sh'   # + jobs/note_cnn.sbatch con su dependencia
./srsync.sh pull
python3 src/audit/bootstrap_ci.py --boots 2000 # IC -> results/tables/ci.md
```

## Síntesis definitiva: LoRA cargado de verdad (re-muestreo 35799, re-evaluación 35802; 2026-11-12)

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
