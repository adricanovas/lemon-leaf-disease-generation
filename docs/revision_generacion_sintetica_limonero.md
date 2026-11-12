# Generación artificial de imágenes de enfermedades en hoja de limonero para corregir sesgos de dataset

**Revisión de viabilidad para un conference paper**
Adrián · Universidad de Murcia · 6 de noviembre de 2026
Dataset de referencia: `Lemon/` (LLD, 1.863 imágenes, 11 clases, CC BY 4.0)

---

## 1. Resumen ejecutivo

1. **La generación sintética de hojas enfermas ya es literatura consolidada, no una apuesta.** Hay GAN (StyleGAN3-T, *Sci. Rep.* 2026; CBAM-LeafGAN, *Comput. Electron. Agric.* 2027; FHWD dual-discriminator, *Plant Methods* 2025), difusión condicionada a severidad (*Comput. Electron. Agric.* 2025), difusión + LoRA + ControlNet con geometría 3D (*Front. Plant Sci.* 2026) y transferencia de lesiones por inpainting (LesionDiff, *Crop Journal* 2026). Generar no es el hueco.
2. **Las ganancias reportadas son modestas y frágiles.** LeafGAN: +7,4% frente a +0,7% de CycleGAN; AR-GAN: +5,2% frente a +0,8% de augmentación clásica; LesionDiff: "+3%" de exactitud media. Nadie reporta saltos de 20 puntos. Un paper que prometa "balancear y subir 2 puntos de accuracy" no aporta nada nuevo a Q1.
3. **La teoría dice que aumentar minorías no mejora el óptimo poblacional si el modelo de score está bien especificado**: sólo reduce varianza de estimación y, si la distribución sintética se desvía, **añade sesgo** (Ma, Lyu & Zhang, arXiv:2606.26053). La pregunta publicable es *cuándo y para qué clase*, no *cuánto*.
4. **FID no sirve como criterio de selección de sintéticos por clase.** Un torneo de 16 métricas sobre 275.472 imágenes (arXiv:2611.02437) muestra que FID es la mejor para un tipo de lesión y no supera al muestreo aleatorio en otra; FID contradice a evaluadores humanos y depende del tamaño muestral (arXiv:2401.09603), oculta sub/sobredispersión (arXiv:2608.24881) y en imagen biomédica no correlaciona con utilidad downstream (arXiv:2502.17160).
5. **Los generadores heredan y a veces amplifican el sesgo del dataset con el que se entrenan** (arXiv:2206.15182), y el bucle autofágico lo amplifica entre generaciones (arXiv:2410.10160). En LLD esto es letal: Cotonet son 225 imágenes **todas** de la misma campaña, finca, dispositivo y sector. Generar más Cotonet refuerza el atajo, no corrige el desbalance.
6. **El atajo por fondo está cuantificado en el dominio.** 8 píxeles del fondo de PlantVillage bastan para un 49,0% de acierto con azar en 2,6% (arXiv:2206.04374); un EfficientNet-B0 con 98,97% cae a 23,58% cuando sólo ve fondo (arXiv:2611.00049). En LLD, además, **cada imagen lleva escrita a mano la etiqueta en español** (README): es una fuga de etiqueta literal, no un sesgo sutil.
7. **Zn-deficiency (n=5) no es un problema de desbalance, es de soporte.** Con 5 imágenes no hay generador entrenable ni validación posible; la literatura lo trata como few-shot (LoRA con 20–50 imágenes y retornos decrecientes, arXiv:2605.11898) o directamente como clase abstenible. Debe reformularse como *open-set / abstención*, no como clase a balancear.
8. **El hueco real está en la intersección**: desbalance de cola **confundido con atributos de adquisición** (campaña, dispositivo, finca, sector) en un cultivo y patosistema poco cubiertos (limonero, 11 clases, plagas + deficiencias). No se ha encontrado ningún trabajo que trate conjuntamente (i) auditoría de confusión, (ii) generación condicionada a atributos y (iii) selección de sintéticos por utilidad downstream en este dominio.

**Veredicto de viabilidad: alta**, con una condición: el paper no puede ser "aplicamos difusión y mejoramos el macro-F1". Debe ser "medimos cuándo el rebalanceo generativo corrige el sesgo y cuándo lo amplifica, y proponemos un protocolo que lo distingue".

---

## 2. Método de búsqueda

| Paso | Detalle |
| :--- | :--- |
| Fuentes primarias | arXiv API (31 consultas por eje, no por palabra clave), Crossref (28 consultas de metadatos por DOI), Semantic Scholar (13 consultas de abstract) |
| Fuentes secundarias | 8 búsquedas web para localizar artículos de revista no indexados en arXiv |
| Registros | 622 recuperados → **604 únicos** tras deduplicar por ID normalizado (sin sufijo de versión) |
| Filtro por título | 480 con algún término del dominio (planta, hoja, cultivo, long-tail, desbalance, síntesis, difusión, GAN, aumento, atajo, sesgo, cítrico) |
| Lectura de abstract | 38 en profundidad |
| Resultado | 24 fichas núcleo + 14 referencias de contexto (métodos y surveys) |
| Ventana | 2015–2026; núcleo 2022–2026, con clásicos obligatorios (PlantVillage 2016, LDAM 2019, logit adjustment 2020) |

Ejes de consulta: (a) generación sintética de hoja/enfermedad, (b) difusión condicionada y control estructural, (c) long-tail / desbalance, (d) sesgo, atajo y confusión en datasets agrícolas, (e) evaluación de datos sintéticos, (f) fundaciones y zero-shot en agricultura. Se excluyeron homónimos ("leaf" en teoría de foliaciones, reacción-difusión en PDE, hojas de plantas ornamentales sin enfermedad).

Nota sobre cuartiles: los Q1 citados (Computers and Electronics in Agriculture, Frontiers in Plant Science, Plant Methods, Plant Phenomics, The Crop Journal, Scientific Reports, Computers in Biology and Medicine) lo son de forma estable en sus categorías JCR; *Plants*, *Smart Agricultural Technology* e *IJMLC* se sitúan en Q1/Q2 o Q2 según categoría y año. Confirmar en JCR antes de enviar.

---

## 3. Mapa de clústeres

| Clúster | Qué resuelve | Qué deja abierto | Referencias núcleo |
| :--- | :--- | :--- | :--- |
| **A. Generación de hoja enferma (GAN)** | Realismo local, textura de lesión, aumento de cola | Evaluación con FID, sin control de atributos de adquisición | LeafGAN, AR-GAN, StyleGAN3-T, CBAM-LeafGAN, FHWD, Olaniyi 2022 (review) |
| **B. Difusión condicionada y control estructural** | Condicionar a severidad, máscara, geometría 3D; preservar identidad de hoja | Coste, memorización con n pequeño, sin protocolo de selección | Egusquiza 2025, Cooper 2026, LesionDiff, AGILE, LLRL, SynthSet |
| **C. Long-tail sin generación** | Pérdida y calibración eficientes (LDAM, logit adjustment, decoupling, cRT) | Ignora que la cola puede estar confundida con el dominio | LDAM, Menon 2020, Kang 2019, surveys 2021/2024 |
| **D. Sesgo, atajo y confusión en datos agrícolas** | Diagnóstico del atajo (fondo, nota manuscrita, dispositivo) | Casi siempre en PlantVillage; diagnóstico sin remedio generativo | Noyan 2022, Molhi 2026, Xu 2023 (datasets), Hilal 2026 (review) |
| **E. Evaluación de sintéticos** | Utilidad downstream, métricas por clase, riesgo de amplificación | Sin instanciación en patología vegetal ni en datasets confundidos | 2606.26053, 2611.02437, 2608.24881, 2401.09603, 2410.10160, 2206.15182 |
| **F. Fundaciones / few-shot** | Preentrenamiento agrícola, adaptación con pocas muestras | No sustituyen al rebalanceo; compiten con él como baseline | SPROUT, AgriCLIP, TMPS, 2511.18989 |

---

## 4. Fichas

Cada ficha cierra con la consecuencia concreta para *este* paper.

### Clúster A — Generación con GAN

**StyleGAN3-T (Aghabalayev et al., *Sci. Rep.* 16, 2026).** Variante equivariante a traslación y libre de alias de StyleGAN3, acoplada a un clasificador híbrido Swin-Transformer + ResNet50; construyen un dataset balanceado de 18.000 imágenes sintéticas de enfermedad. *Para este paper:* es el competidor directo del baseline incondicional; su clasificador híbrido es un baseline razonable, pero su evaluación no controla campaña ni dispositivo, que es justo lo que aquí hay que romper.

**CBAM-LeafGAN (Thakre & Chakole, *Comput. Electron. Agric.* 256, 2027, en prensa).** StyleGAN con atención selectiva CBAM para síntesis de enfermedad en hoja de mango, con reconocimiento explicable. *Para este paper:* demuestra que "una GAN con atención + Grad-CAM" ya está publicado en Q1; replicarlo en limonero no es contribución. Sirve como cita de estado del arte y como baseline arquitectónico.

**FHWD, dual-discriminator (Wang et al., *Plant Methods* 21, 2025).** Aumento en dominio de frecuencia/wavelet con un segundo discriminador sobre componentes de alta frecuencia para forzar nitidez y textura fina. *Para este paper:* relevante metodológicamente porque la deficiencia nutricional (clorosis difusa) y las lesiones de ácaro se distinguen por textura de alta frecuencia y color, no por forma; el criterio de alta frecuencia es un candidato mejor que FID para validar sintéticos de estas clases.

**LeafGAN (Cap et al., arXiv:2002.10100).** Traducción imagen-a-imagen sana→enferma con atención propia; +7,4% de diagnóstico en pepino de 5 clases frente a +0,7% de CycleGAN. *Para este paper:* fija la referencia de "cuánto es realista esperar" y aporta la idea clave de preservar el fondo original al transferir sólo la región de la lesión —inverso a lo que necesita LLD, donde el fondo es precisamente el confundidor.

**AR-GAN (Nazki et al., arXiv:1909.11915).** Traducción no supervisada con pérdida de reconstrucción de activaciones; +5,2% frente a +0,8% de augmentación clásica sobre 2.789 imágenes de tomate desbalanceadas. *Para este paper:* primer precedente de rebalanceo generativo en un dataset desbalanceado de hojas; su comparación "+generativo vs +clásico" es el mínimo exigible en ablación.

**Olaniyi et al. (arXiv:2204.04707).** Revisión sistemática de GAN para aumento de datos agrícolas (clasificación, detección, segmentación). *Para este paper:* justifica la elección de familia generativa y aporta la taxonomía de tareas; evita tener que revisar 60 papers de GAN agrícola en la introducción.

### Clúster B — Difusión condicionada

**Egusquiza et al. (*Comput. Electron. Agric.* 229:109690, 2025).** Difusión con condicionamiento de regresión sobre el *grado* de enfermedad: generan datasets con severidad graduada, no sólo etiqueta. *Para este paper:* es el mejor precedente de "condicionar a una variable agronómica". Trasladado aquí, la variable de condicionamiento deja de ser la severidad y pasa a ser el atributo de adquisición (campaña, dispositivo, finca), que es la aportación diferencial.

**Cooper, Hartley & French (*Front. Plant Sci.* 17, 2026).** Geometría de hoja generada proceduralmente en Blender (máscaras exactas) + Stable Diffusion con LoRA y ControlNet para colocar la lesión; evaluado en segmentación con un subconjunto restringido de PlantVillage. *Para este paper:* resuelve el problema de la máscara (no hace falta anotar 1.863 hojas) y demuestra que la combinación 3D + difusión es publicable en Q1 en 2026. También marca el estándar de rigor: evaluar en la tarea downstream, no en FID.

**LesionDiff (Wu et al., *Crop Journal* 14:1051–1063, 2026).** Preprocesado que localiza lesiones, módulo de aumento que captura diversidad visual/semántica y módulo de generación que rellena regiones enmascaradas; +3% de exactitud media de diagnóstico. *Para este paper:* es la plantilla para las clases con lesión localizada (LeafMiner, Thrips, RedMite, Cotonet), donde el inpainting preserva la hoja real y sólo inventa el síntoma —mucho menor riesgo de memorizar el fondo.

**AGILE (Ranario et al., arXiv:2503.22019).** Difusión con embeddings de texto optimizados y guiado de atención para traducir imagen y etiqueta entre dominios manteniendo semántica de objeto. *Para este paper:* aporta la alternativa "traducir en vez de generar": convertir una hoja sana de C1/Pixel en una hoja equivalente de C4/Sony. Es el camino para romper la confusión sin inventar morfología.

**LLRL (Yu et al., *Plant Phenomics* 7:100058, 2025).** IG-Net genera hojas enfermas pareadas para aprender representación de lesión guiada por localización y estimar severidad sin confundir fondo con lesión. *Para este paper:* refuerza que el fondo es el enemigo declarado en la literatura de severidad; su evaluación guiada por localización es un criterio de selección de sintéticos más informativo que una distancia global.

**SynthSet (Heschl et al., arXiv:2411.03505)** y **PlantPlotGAN (Lopes et al., arXiv:2310.18268).** Difusión para segmentación en agricultura de precisión; GAN informada por física que genera parcelas multiespectrales con índices de vegetación realistas y mejora la detección temprana. *Para este paper:* puente con la línea de teledetección del grupo; PlantPlotGAN es el precedente de "el sintético debe respetar la física de la señal", argumento trasladable a color/iluminación en fotografía de laboratorio.

### Clúster C — Long-tail sin generación (baselines obligatorios)

**LDAM + DRW (Cao et al., arXiv:1906.07413).** Margen dependiente de la distribución de etiquetas y aplazamiento del re-ponderado. **Logit adjustment (Menon et al., arXiv:2007.07314).** Ajuste post-hoc o en la pérdida por frecuencia de clase. **Decoupling/cRT (Kang et al., arXiv:1910.09217).** Reentrenar el clasificador con balanceo tras aprender la representación. *Para este paper:* son los tres baselines que un revisor exigirá antes de aceptar que hace falta generar nada; si la difusión condicionada no bate a logit adjustment en la cola, el resultado publicable es exactamente ése.

**Surveys (Zhang et al., arXiv:2110.04596; Zhang et al., arXiv:2408.00483).** Taxonomías de ocho dimensiones del aprendizaje long-tail. *Para este paper:* dan el vocabulario y la tabla de métodos para la sección de related work en tres párrafos.

**Saleem et al. (arXiv:2406.13081).** Augmentación específica por clase elegida por algoritmo genético en soja con clases confundidas; 97,61% de precisión media por clase y saltos de 83,01→88,89 y 85,71→94,05 en las clases difíciles, con sólo reentrenar la capa lineal. *Para este paper:* es el precedente más cercano a "desbalance + confusión" y demuestra que el problema se puede atacar sin generación; también aporta el truco de evaluar políticas de aumento con linear probing, que abarata enormemente el barrido de ablaciones.

### Clúster D — Sesgo, atajo y confusión

**Noyan (arXiv:2206.04374).** Con 8 píxeles del fondo de PlantVillage, 49,0% de acierto (azar 2,6%). **Molhi et al. (arXiv:2611.00049).** Protocolo de tres condiciones (original / sólo hoja / sólo fondo): 98,97% → 96,62% → 23,58%, con coeficiente de sesgo de fondo 0,762. *Para este paper:* el segundo es directamente el protocolo de auditoría que hay que instanciar en LLD (con la variante de la nota manuscrita), y da una métrica citable ("background bias coefficient") para comparar antes/después del rebalanceo.

**Xu et al. (arXiv:2312.07905; arXiv:2305.11533).** Taxonomía de datasets de enfermedad y de sus imperfecciones (limitados, ruidosos, desbalanceados, confundidos). **Hilal et al. (arXiv:2610.07087).** Revisión data-céntrica: los datasets de laboratorio carecen de diversidad ambiental y de balance de clases, y eso explica la falta de generalización en campo. *Para este paper:* son las citas que legitiman que la contribución es *data-centric*, y evitan que un revisor lo lea como "otro clasificador".

**Benabbas et al. (arXiv:2511.18989)** y **Nogami et al. (arXiv:2510.12909).** La brecha académico-práctica en diagnóstico: modelos con 99% en PlantVillage que fallan en campo; adaptación con pocas muestras del dominio objetivo y muestreo priorizado. *Para este paper:* fijan la línea base conceptual de la evaluación cruzada por dominio (cross-device, leave-one-campaign-out) y ofrecen baselines de adaptación baratos.

### Clúster E — Evaluación de sintéticos (el corazón metodológico)

**Ma, Lyu & Zhang (arXiv:2606.26053).** Marco teórico: separa el efecto de la augmentación en (i) cambio de ponderación efectiva de clase y (ii) discrepancia entre distribución sintética y real; bajo modelos de score bien especificados, la augmentación no puede mejorar el óptimo poblacional de AUROC/AUPRC/balanced accuracy/F1, sólo reducir varianza, y puede introducir sesgo. *Para este paper:* es la cita que convierte el resultado negativo en contribución. Si en LLD el rebalanceo generativo no mejora la cola, hay teoría que lo explica y un protocolo que lo mide.

**Kumarasinghe, Bui & Ghanbarzadeh (arXiv:2611.02437).** Torneo de 16 métricas de calidad sobre 275.472 imágenes sintéticas: ninguna sirve para todas las clases; FID gana en una y no supera al azar en otra; FID no detecta memorización. *Para este paper:* justifica formalmente "selección por clase y por utilidad downstream" frente a "filtrar por FID", que es lo que hace el 90% de la literatura de plantas.

**Jayasumana et al. (arXiv:2401.09603)** y **Chen (arXiv:2608.24881).** FID contradice a humanos, no refleja mejoras graduales, depende del tamaño muestral (CMMD como alternativa); FID no distingue subdispersión de sobredispersión. **Wu et al. (arXiv:2502.17160).** En retina, FID no se alinea con la métrica de la tarea; el estándar es entrenar con el sintético y evaluar downstream. *Para este paper:* tres citas para una sola frase de la introducción: "FID no es una métrica de utilidad". Y la decisión de diseño: FID sólo como diagnóstico, nunca como criterio de selección.

**Mikołajczyk et al. (arXiv:2206.15182).** GAN condicionales e incondicionales heredan el sesgo del dataset y a veces lo amplifican, generando correlaciones espurias más fuertes. **Zhang et al. (arXiv:2410.10160).** En un bucle autofágico generador-clasificador, las métricas de equidad cambian entre generaciones; el sesgo de subgrupo puede amplificarse. *Para este paper:* son la evidencia directa de la hipótesis peligrosa: en LLD, aumentar Cotonet desde una única campaña *aumenta* la correlación espuria campaña↔clase. Esta es la contribución negativa que hace original el paper.

**Jiang, Subedar & Tickoo (arXiv:2605.03221).** Pipeline de difusión con inpainting y post-selección out-of-distribution para cola larga en ISIC2019; los métodos existentes (arquitecturas, pérdidas rebalanceadas, aumento manual) dan mejoras marginales. **Shin et al. (arXiv:2306.07200).** Rellenar la cola con texto-a-imagen ingenuo da ganancias marginales porque no refleja la distribución real; con Textual Inversion sí mejora. **Dushenev et al. (arXiv:2605.11898).** LoRA sobre 20–50 imágenes reales de la clase rara; mejora recall y F1 de la clase rara con retornos decrecientes al subir el ratio sintético/real; evaluación sólo sobre imágenes reales. *Para este paper:* dan el presupuesto mínimo de imágenes por clase (20–50), la forma de la curva dosis-respuesta (a explorar 0,25/0,5/1/2/4) y la regla de evaluar siempre en real.

### Clúster F — Fundaciones y few-shot (contexto y competencia)

**SPROUT (Xiang et al., arXiv:2603.27519).** Modelo de difusión fundacional entrenado con 2,6 M de imágenes de campo para fenotipado denso. **Tan et al. (arXiv:2512.19632).** Difusión ajustada para generar canola/soja, traducción indoor→outdoor con DreamBooth y alineamiento con preferencia de expertos; IS/FID y clasificación downstream. *Para este paper:* SPROUT es la alternativa "preentrenar en vez de generar" que un revisor puede oponer; Tan et al. aporta la idea de **alinear el generador con preferencia de expertos**, que aquí se traduce en validación agronómica de las sintéticas (ver §7.6).

**Saeidan (arXiv:2606.21267).** FastGAN sobre datos hiperespectrales de hoja de haba con pulgón; 10.000 sintéticas y comparación de cuatro arquitecturas. *Para este paper:* único precedente de pulgón sintético y ejemplo de que FID "estable" se reporta como validación sin más —justo la práctica que este paper critica.

**Abrar et al. (arXiv:2606.14871).** Ensamble InceptionV3+MobileNetV2 con entrenamiento adversarial sobre un dataset de hoja de limón de 1.354 imágenes y 9 clases; 99,27% de exactitud. *Para este paper:* es el competidor más directo en limonero y el mejor argumento para la introducción: 99,27% en un split aleatorio de un dataset pequeño y desbalanceado es exactamente el número que la literatura data-céntrica predice que no sobrevive a un cambio de campaña. También es el dataset externo natural para validación cruzada de dominio.

---

## 5. Auditoría del dataset LLD: el desbalance está confundido

LLD: 1.863 imágenes, 11 clases, desbalance 93,2:1 (466 sanas / 5 Zn), 5 campañas (C1–C5), 2 fincas (F1 El Colorado, F2 El Alcaraván), 2 dispositivos (M = Pixel 9, 2268 px; C = Sony RX100 VII, 5472 px), sectores S1–S5.

### 5.1 Clase × campaña

| Clase | n | C1 | C2 | C3 | C4 | C5 | Campañas | H(campaña) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Healthy | 466 | 3 | 320 | 136 | 0 | 7 | 4 | 0,71 |
| Thrips | 317 | 12 | 41 | 88 | 54 | 122 | 5 | 1,41 |
| RedMite | 251 | 18 | 0 | 201 | 32 | 0 | 3 | 0,63 |
| Cotonet | 225 | 0 | 0 | 0 | 0 | 225 | **1** | **0,00** |
| Aphid | 131 | 7 | 88 | 36 | 0 | 0 | 3 | 0,78 |
| MagnesiumDef. | 128 | 0 | 4 | 0 | 124 | 0 | 2 | 0,14 |
| IronDef. | 115 | 0 | 34 | 14 | 65 | 2 | 4 | 1,01 |
| LeafMiner | 104 | 11 | 29 | 53 | 5 | 6 | 5 | 1,25 |
| NitrogenDef. | 74 | 0 | 9 | 7 | 57 | 1 | 4 | 0,74 |
| ManganeseDef. | 47 | 0 | 16 | 5 | 26 | 0 | 3 | 0,93 |
| ZincDef. | 5 | 0 | 3 | 0 | 2 | 0 | 2 | 0,67 |

H = entropía de Shannon de la distribución de la clase entre campañas (máx. log 5 = 1,61).

### 5.2 Confusiones perfectas

| Clase | Finca | Dispositivo | Sectores | Fechas |
| :--- | :--- | :--- | ---: | ---: |
| Cotonet | 225/225 F1 | 225/225 Sony | 1 | 1 |
| RedMite | 251/251 F2 | 233/251 Sony | 3 | 3 |
| MagnesiumDeficiency | 124/128 F2 | 124/128 Sony | 3 | 2 |
| Healthy | 330/466 F1 | 323/466 Pixel | 3 | 4 |
| ZincDeficiency | 3 F1 / 2 F2 | 3 Pixel / 2 Sony | 2 | 2 |

**Lectura:** para 225 de las 1.863 imágenes (12,1%) la etiqueta es una función determinista de los metadatos de adquisición. Un modelo que aprenda "Sony + F1 + julio ⇒ Cotonet" acierta el 100% de esa clase sin mirar la hoja. Y como Cotonet es la cuarta clase más grande, el macro-F1 global queda inflado por una clase trivialmente separable.

### 5.3 Confusión fotométrica

| Clase | Luminancia media (σ) | Nitidez mediana (var. laplaciana) | Ancho dominante |
| :--- | ---: | ---: | ---: |
| Cotonet | 162,4 (7,3) | 291,3 | 5472 |
| Aphid | 153,8 (19,1) | 102,0 | 2268 |
| Healthy | 150,0 (19,3) | 120,9 | 2268 |
| RedMite | 148,9 (9,4) | 227,4 | 5472 |

Cotonet es la clase más brillante (162,4) y la más nítida (291,3); Aphid la menos nítida (102,0). Un umbral sobre dos píxeles de estadísticos globales separa parcialmente clases enteras. Cualquier ganancia atribuida al "realismo" del generador debe descartar primero que no viene de haber replicado la iluminación y la nitidez de la campaña.

### 5.4 Fuga de etiqueta literal

El README documenta que **cada imagen contiene una nota manuscrita con el nombre de la clase en español**. No es un sesgo sutil: es la etiqueta escrita dentro de la imagen. La auditoría debe incluir un test con la nota enmascarada (o un recorte de hoja) como condición base. Si el macro-F1 cae al enmascarar, ningún resultado de rebalanceo es interpretable hasta arreglarlo.

### 5.5 Implicación para el diseño

El desbalance de LLD no es "faltan imágenes de la cola", es **"faltan combinaciones de (clase × campaña × dispositivo × finca)"**. La consecuencia metodológica es directa y es la tesis del paper: *el objetivo del rebalanceo no es la paridad de conteo, es la paridad de cobertura*. Formalmente, para cada clase c se define el soporte observado S(c) ⊆ Campañas × Dispositivos × Fincas y la cobertura relativa |S(c)| / |S| ; el rebalanceo generativo debería maximizar la cobertura de la cola con presupuesto sintético fijo, no igualar n_c.

---

### 5.6 El formato no es cosmético: JPEG y RAW como atributos de adquisición

Comprobado sobre los propios ficheros: LLD es **100% JPEG** (1.863 `.jpg`, ningún RAW ni PNG en `images/` ni en `rename_log.csv`), y **las tablas de cuantización JPEG no son iguales entre dispositivos**. Parseando el segmento DQT (marcador `FFDB`) de **las 1.863 imágenes** (`src/audit/jpeg_dqt.py`, resultados en `results/tables/jpeg_quality.csv`):

| Dispositivo | n | Paso del coeficiente DC (tabla de luminancia) | Calidad JPEG (IJG) | Tablas distintas |
| :--- | ---: | ---: | ---: | ---: |
| M — Google Pixel 9 | 595 | 3 | **Q95** | 1 |
| C — Sony RX100 VII | 1.268 | 1 | **Q100** | 1 |

Cada dispositivo usa **una única** tabla de cuantización en todas sus imágenes (q_luma es constante por dispositivo). Una versión anterior de esta tabla citaba Q79 para M y Q97 para C a partir de 6 imágenes por clase; esos valores estaban mal estimados y quedan corregidos por el parseo exhaustivo.

No hay ni una imagen de Pixel con tabla de Sony ni al revés: **la calidad de compresión está perfectamente confundida con el dispositivo**, y el dispositivo está confundido con la clase (Cotonet 225/225 Sony; Aphid 95/131 y Healthy 323/466 Pixel). Un clasificador puede estimar el nivel de compresión en dos estadísticos y usarlo como proxy de la etiqueta. Este atributo **no está registrado en `metadata.csv`** y es tan informativo como la luminancia o la nitidez.

Consecuencias operativas:

- **PNG no es una línea de investigación, es una decisión de fontanería.** Hay que generar y almacenar en PNG/float para no acumular doble compresión y para conservar máscaras alfa, pero el sintético debe **re-codificarse con el codificador del dispositivo objetivo** (Q95 si imita a M, Q100 si imita a C). Si no, el sintético lleva una firma de compresión distinta de la real y un detector trivial separa real de sintético, con lo que el clasificador aprende "compresión = sintético".
- **RAW sí es una línea de investigación**, pero no como formato de salida: como *espacio de generación*. La imagen observada es `JPEG(ISP(RAW))`; el confundidor de dispositivo de este dataset es en buena parte un confundidor de ISP y de codificación. Generar en espacio lineal no procesado permite controlar iluminante, exposición, balance de blancos y ruido de sensor con semántica física, y permite **canonicalizar** los dos dispositivos a un espacio común (desprocesado / ISP inverso) antes de clasificar. Precedentes directos: desprocesado para aprender en RAW (Brooks et al., arXiv:1811.11127), RAW-to-RAW aprendido (Zamir et al., arXiv:2003.07761; Perevozchikov et al., arXiv:2404.10700), ISP inverso paramétrico (Kim et al., arXiv:2312.13313) y —lo más relevante— aumento en dominio RAW con ruido modelado que mejora el reconocimiento en condiciones diversas (Yoshimura et al., arXiv:2210.16046).
- **Límite duro:** el RAW no se puede recuperar de un JPEG; el ISP inverso es un problema mal planteado y sólo aproximable con un prior aprendido. Una línea RAW exige una **campaña pareada** (mismas hojas, RAW + JPEG, ambos dispositivos): el Sony RX100 VII dispara RAW y el Pixel 9 guarda DNG en modo Pro. ~200–300 hojas en una sesión resuelven el problema, pero hay que agendarlo con la próxima campaña de campo: las hojas no se conservan.

Escalera de ambición, para no reventar el plazo del conference paper:

| Nivel | Qué añade | Datos nuevos | Coste | Valor |
| :--- | :--- | :--- | :--- | :--- |
| **L0** | Medir cuánto de la brecha de dispositivo explica la compresión sola (re-comprimir Sony a Q95, re-codificar Pixel a Q100) y generar el sintético con el codificador del dispositivo objetivo | No | 1–2 días | Alto: ablation barata y muy citable |
| **L1** | Desprocesado / canonicalización ISP de ambos dispositivos; medir el confound gap antes y después; generar en espacio lineal y comparar con generación en sRGB | Sesión pareada | 2–3 semanas | Muy alto: es la contribución novedosa |
| **L2** | Síntesis a nivel de sensor: modelo de ruido Poisson-Gauss + simulación de ISP + randomización de dispositivo | Sesión pareada amplia | 1–2 meses | Paper propio (revista), no workshop |

Recomendación: **L0 entra en el conference paper actual** (y obliga a documentar la calidad JPEG por dispositivo en el README del dataset, que es una mejora del release independientemente del paper); **L1 es la extensión a revista**; **L2 es un segundo paper**. Si se quiere L1 en el conference paper, hay que sacrificar el barrido dosis-respuesta completo.

## 6. Viabilidad

### 6.1 Técnica — alta

- **Datos suficientes para clases medias:** 47–466 imágenes por clase permiten LoRA por clase (se reporta funcionamiento con 20–50, arXiv:2605.11898) y fine-tuning de Stable Diffusion / SDXL.
- **Máscaras sin anotar:** segmentación automática de hoja (SAM/Grounded-SAM) más la rejilla de 5 cm impresa en el fondo permite un pipeline de enmascarado y escalado fiable; o la vía Blender+ControlNet de Cooper et al. 2026 si se quiere máscara exacta.
- **Coste:** un fine-tuning LoRA por clase en una GPU de 24 GB es cuestión de horas; 11 clases y 3 semillas siguen siendo manejable en una sola máquina.
- **Reproducibilidad:** LLD es CC BY 4.0 y ya trae splits estratificados 70/15/15 y 5-fold, metadatos por imagen y hashes; el coste de preparación del benchmark ya está pagado.

### 6.2 Científica — alta con el framing correcto

- Publicable como *data-centric / benchmark* en Q1 de agricultura (CEA, Plant Methods, Plant Phenomics, Front. Plant Sci.) o como workshop en CVPPA/NeurIPS Datasets & Benchmarks si se quiere revisión rápida.
- **No publicable** como "difusión en limonero con +2% de accuracy": hay al menos cinco trabajos 2025–2026 con esa forma exacta en revistas Q1, tres de ellos con atención, wavelet o alias-free.
- El hueco defendible es la tríada auditoría de confusión + generación condicionada a atributos + selección por utilidad. La intersección es lo que ningún paper de los revisados cubre a la vez.

### 6.3 Riesgos reales

| Riesgo | Gravedad | Mitigación |
| :--- | :--- | :--- |
| Test set comparte el confound ⇒ métricas infladas y revisable en 10 minutos | Alta | Evaluación principal en leave-one-campaign-out y cross-device; split aleatorio sólo como referencia |
| Zn con n=5: generador no entrenable, validación imposible | Alta | Excluir de generación; tratarla como open-set/abstención y reportarla aparte |
| Memorización del generador con n pequeño (riesgo de copiar la nota manuscrita) | Media | Enmascarar la nota; test de duplicados por pHash contra el set real; inspección experta |
| El sintético replica el atajo (fondo, brillo, nitidez) | Alta | Condicionar a atributos; test background-only por clase; comparar contra la condición "sólo metadatos" |
| FID como métrica principal ⇒ revisor escéptico | Media | FID sólo como diagnóstico; métrica principal = utilidad downstream por clase |
| Sin validación agronómica, el sintético puede ser agronómicamente imposible (p. ej. clorosis con patrón de ácaro) | Media | 2 expertos, ~120 imágenes, kappa de Cohen; reportar tasa de aceptación por clase |

---

## 7. Vía de investigación propuesta (conference paper)

### 7.1 Pregunta

**¿Corrige el desbalance la generación de imágenes sintéticas en un dataset de hoja de limonero donde la clase está confundida con la adquisición, o sólo reproduce el atajo con más píxeles?**

### 7.2 Hipótesis

- **H1 (diagnóstica).** Una parte medible de la brecha de cola de LLD se explica por confusión de adquisición, no por falta de muestras: un clasificador entrenado sólo con metadatos (campaña, dispositivo, finca, sector) y un test background-only superan ampliamente el azar en las clases con baja cobertura (Cotonet, RedMite, Mg).
- **H2 (método).** Con presupuesto sintético fijo, la generación condicionada a atributos de adquisición mejora el recall de cola más que la generación condicionada sólo a clase, y no degrada la cabeza.
- **H3 (comparación).** La paridad de cobertura (cubrir combinaciones ausentes) bate a la paridad de conteo (igualar n) en el split leave-one-campaign-out.
- **H4 (negativa, publicable).** Por encima de un ratio sintético/real crítico, la utilidad cae y el modelo se vuelve más dependiente del atajo (sube el background bias coefficient).

### 7.3 Contribuciones

| # | Contribución | Evidencia que la sostiene |
| :--- | :--- | :--- |
| C1 | **Auditoría de confusión de LLD**: cuantificación de soporte por clase, clasificador sólo-metadatos, test background-only, test de nota manuscrita enmascarada | Tablas de §5 ya calculadas sobre los metadatos reales |
| C2 | **Protocolo de evaluación confound-controlled** (leave-one-campaign-out, cross-device, atributo-held-out) con métricas de brecha | Práctica ausente en los papers de generación revisados; estándar en la literatura de generalización |
| C3 | **Rebalanceo generativo guiado por cobertura** con selección por utilidad downstream por clase | Teoría de 2606.26053 + evidencia empírica de 2611.02437 |
| C4 | **Curva dosis-respuesta sintético/real** con punto de retorno decreciente y su relación con la cobertura | Retornos decrecientes documentados en 2605.11898; falta en el dominio |

### 7.4 Diseño experimental

**Splits (4 escenarios, mismos folds para todos los métodos):**
1. Estratificado 70/15/15 (el del repositorio) — referencia, comparable con la literatura.
2. Leave-one-campaign-out ×5 — mide generalización a campaña nueva.
3. Cross-device M→C y C→M — mide generalización a dispositivo nuevo (proxy barato de campo).
4. Atributo-held-out: reservar (C4, F1) y evaluar ahí las clases con cobertura suficiente.

**Baselines (todos con el mismo backbone, p. ej. ResNet50 o EfficientNet-B0 preentrenado):**
| Familia | Método |
| :--- | :--- |
| Sin rebalanceo | cross-entropy |
| Remuestreo | random oversampling de cola |
| Pérdida | class-weighted CE, LDAM+DRW (1906.07413), logit adjustment (2007.07314), cRT/decoupling (1910.09217) |
| Aumento clásico | flip/rotación/color jitter, y política por clase tipo 2406.13081 |
| Generativo incondicional | StyleGAN3-T o DCGAN por clase (baseline del estado del arte) |
| Generativo condicionado a clase | difusión + LoRA por clase, prompt sólo con la etiqueta |
| **Propuesto: condicionado a atributos** | LoRA + prompt/embedding con (clase, campaña, dispositivo, finca, sector) y, cuando aplique, inpainting de lesión con máscara |
| Fundación (techo) | linear probe sobre SPROUT/AgriCLIP, para saber cuánto es representación y cuánto es datos |

**Barrido:** ratio sintético/real ∈ {0,25; 0,5; 1; 2; 4} × 3 semillas × 5 folds, con selección de sintéticos por clase mediante un *proxy* barato (linear probe sobre features congeladas, como en 2406.13081) y validación final sólo con el modelo completo.

**Condición de control imprescindible:** un "generador placebo" que empareja el número de imágenes pero muestrea de la distribución real (bootstrap del train). Si el método propuesto no bate al placebo, la ganancia es de cantidad de datos, no de generación.

### 7.5 Métricas

- **Principales:** macro-F1, balanced accuracy, recall de cola (Zn excluida, Mn, N, Mg), worst-class recall, y F1 por clase con IC bootstrap.
- **De sesgo:** *background bias coefficient* (protocolo de 2611.00049), exactitud del clasificador sólo-metadatos, y **confound gap** = F1(leave-one-campaign-out) − F1(split aleatorio). Un método que sube el split aleatorio y no mueve el confound gap no ha corregido nada.
- **De realismo (secundarias, nunca criterio):** FID/KID por clase, precisión/recall de un detector de sintéticas (test de que el sintético no es trivialmente distinguible), distancia de pHash al vecino real más cercano (memorización), y tasa de aceptación experta.
- **Estadística:** 3 semillas × 5 folds, test de Wilcoxon pareado por fold, corrección de Holm; reportar media ± desviación, no el mejor fold.

### 7.6 Validación agronómica

Dos evaluadores (idealmente agrónomos del grupo o del IMIDA) puntúan 120 imágenes: 40 sintéticas de 3 clases con lesión visible (Thrips, Cotonet, LeafMiner) y 80 reales mezcladas, a ciegas, con tres preguntas: (i) ¿es una hoja de limonero?, (ii) ¿la etiqueta es correcta?, (iii) ¿la sintomatología es agronómicamente plausible? Métrica: kappa de Cohen entre evaluadores y tasa de aceptación por clase. Esto es lo que convierte "9 de cada 10 revisores no ven la diferencia" en evidencia.

### 7.7 Qué no se promete

- No se promete SOTA en PlantVillage ni comparación con benchmarks públicos masivos.
- No se promete validez diagnóstica: el sistema es un apoyo, no un diagnóstico.
- No se promete generalización a otros cítricos; el dataset externo (1.354 imágenes / 9 clases, arXiv:2606.14871) se usa sólo como test de estrés de dominio.
- No se balancea Zn: se declara como limitación estructural del dataset.

---

## 8. Encaje en venue

### 8.1 Opciones (verificar CFP y fechas antes de comprometerse)

| Venue | Tipo | Encaje | Riesgo |
| :--- | :--- | :--- | :--- |
| **CVPPA** (workshop de visión para fenotipado y agricultura, co-ubicado en ICCV/ECCV) | workshop, ~8 pág. | Alto: audiencia exacta, revisión rápida, acepta benchmarks | No cuenta como publicación "grande" en algunos sexenios |
| **NeurIPS Datasets & Benchmarks** | track | Alto si se libera LLD + sintéticos + protocolo | Exige release y documentación ejemplar |
| **ECPA / congreso de agricultura de precisión** | congreso | Medio: audiencia agronómica, menos exigencia metodológica | Menor visibilidad CS |
| **ICLR/NeurIPS workshop on synthetic data** | workshop | Medio-alto: la parte teórica (H3/H4) encaja | Audiencia no conoce el dominio |
| Extensión posterior: **Computers and Electronics in Agriculture**, **Plant Methods**, **Plant Phenomics**, **Front. Plant Sci.** | Q1 | Natural tras el workshop | Ciclo 3–6 meses |

### 8.2 Títulos candidatos

1. *Coverage, Not Counts: Attribute-Conditioned Synthesis for Confounded Long-Tailed Lemon Leaf Disease Classification*
2. *Synthetic Leaves, Real Shortcuts: When Generative Rebalancing Amplifies Confounds in Plant Disease Datasets*
3. *Auditing and Rebalancing the Lemon Leaf Dataset (LLD): A Data-Centric Generative Benchmark*

El (2) es el más arriesgado y el más citable: convierte el resultado negativo en tesis.

### 8.3 Esqueleto (8 páginas, referencias incluidas)

| Sección | Páginas | Contenido |
| :--- | ---: | :--- |
| Intro | 1,0 | 99% en split aleatorio vs fracaso en campo; LLD y su confusión; tres contribuciones |
| Related work | 1,0 | 3 párrafos: generación de hoja enferma / long-tail / evaluación de sintéticos. Cada uno cierra en el hueco |
| LLD + auditoría | 1,5 | Tablas de §5, protocolo de auditoría, métricas de cobertura |
| Método | 1,5 | Generación condicionada, selección por utilidad, política de presupuesto |
| Experimentos | 2,0 | 4 escenarios × 9 métodos, curvas dosis-respuesta, ablaciones, validación experta |
| Limitaciones | 0,5 | Zn, una sola especie, laboratorio |
| Conclusiones + refs | 0,5 + 1,0 | — |

Presupuesto de referencias: ~26 entradas. Las 24 fichas núcleo caben; las 14 secundarias se citan o se dejan como lectura.

---

## 9. Plan (5 semanas desde hoy)

| Semana | Tarea | Criterio de aceptación |
| :--- | :--- | :--- |
| 1 | Cerrar auditoría C1: clasificador sólo-metadatos, background-only, nota enmascarada, tabla de cobertura | Tabla de auditoría con IC; decisión sobre Zn (open-set) tomada |
| 1–2 | Pipeline de generación: segmentación de hoja, LoRA por clase, inpainting de lesión en 3 clases | 200 sintéticas por clase con máscara y metadatos; test de duplicados pasado |
| 2 | Baselines no generativos completos en los 4 escenarios | Tabla de resultados con 5 folds × 3 semillas, todas las celdas |
| 3 | Generación condicionada a atributos + selección por utilidad | Bate al placebo y a logit adjustment en recall de cola, o se documenta que no |
| 3–4 | Barrido dosis-respuesta y ablaciones (condición sólo-clase vs atributos) | Curva con punto de retorno; confound gap por método |
| 4 | Validación experta | kappa ≥ 0,6 y tasa de aceptación por clase reportadas |
| 5 | Escritura, figuras, release (dataset + prompts + checkpoints LoRA + splits) | PDF a 8 páginas, repo con DOI |

**Orden de corte si aprieta:** (1) validación experta → reducir a 60 imágenes; (2) clase Zn → ya fuera; (3) escenario cross-device → mantener sólo leave-one-campaign-out; (4) ablación de arquitectura generativa → una sola familia (difusión); (5) el escenario estratificado aleatorio es lo último que se cae, porque es la comparación con la literatura.

**Camino crítico:** la auditoría C1. Sin el test de nota manuscrita y el background-only, cualquier resultado posterior es indefendible y hay que rehacerlo.

---

## 10. Decisiones abiertas

| Decisión | Opciones | Recomendación | Default si no se decide |
| :--- | :--- | :--- | :--- |
| Estado de Zn (n=5) | (a) excluir; (b) open-set/abstención; (c) generar desde Mg/Fe por transferencia de estilo | (b), con (c) como experimento exploratorio declarado | Excluir de todas las tablas y mencionarla en limitaciones |
| Nota manuscrita | (a) enmascarar en todo el dataset; (b) enmascarar sólo en test; (c) dejarla | (a), y publicar el delta como resultado de auditoría | (a) |
| Modelo generativo | (a) SDXL + LoRA; (b) SD3.5; (c) sólo open-weight | (a)/(c) para permitir release de sintéticos con licencia compatible | SDXL + LoRA |
| Release de sintéticos | (a) sí, con DOI; (b) sólo prompts y checkpoints; (c) no | (a): es lo que hace citable el benchmark | (b) |
| Venue | CVPPA vs NeurIPS D&B | CVPPA si se busca feedback rápido; D&B si el release está pulido | CVPPA |
| Autoría agronómica | incluir a quien valide las imágenes | Incluir: sin firma experta la validación no es creíble | Consultar antes de la semana 4 |

---

## 11. Referencias

### Revistas (Q1 salvo indicación)

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419
2. Egusquiza, I., Benito-Del-Valle, L., Picón, A., et al. (2025). When synthetic plants get sick: disease graded image datasets by novel regression-conditional diffusion models. *Computers and Electronics in Agriculture*, 229, 109690. https://doi.org/10.1016/j.compag.2024.109690
3. Muhammad, A., Salman, Z., Lee, K., & Han, D. (2023). Harnessing the power of diffusion models for plant disease image augmentation. *Frontiers in Plant Science*, 14, 1280496. https://doi.org/10.3389/fpls.2023.1280496
4. Wang, C., Xia, Y., Xia, L., et al. (2025). Dual discriminator GAN-based synthetic crop disease image generation for precise crop disease identification. *Plant Methods*, 21. https://doi.org/10.1186/s13007-025-01361-0
5. Aghabalayev, S., Abdalla, A., Hai, T., et al. (2026). StyleGAN3-T: an alias-free generative framework for synthetic plant disease image augmentation and recognition. *Scientific Reports*, 16. https://doi.org/10.1038/s41598-026-46729-x
6. Thakre, P., & Chakole, J. (2027, en prensa). CBAM-LeafGAN: a selective attention-guided StyleGAN framework for mango leaf disease image synthesis and explainable recognition. *Computers and Electronics in Agriculture*, 256, 112409. https://doi.org/10.1016/j.compag.2026.112409
7. Thakre, P., & Chakole, J. (2026). Explainable diffusion-based generative modeling and color space integration for plant leaf disease recognition. *International Journal of Machine Learning and Cybernetics*, 17. https://doi.org/10.1007/s13042-026-03201-6 (Q2/Q3; se cita como ejemplo, no como Q1)
8. Wu, X., Wan, Q., Yu, Y., et al. (2026). LesionDiff: synthetic data via lesion information transfer diffusion model facilitates plant disease diagnosis. *The Crop Journal*, 14, 1051–1063. https://doi.org/10.1016/j.cj.2026.01.011
9. Cooper, E., Hartley, Z., & French, A. (2026). Synthetic plant disease image generation to improve segmentation tasks in low-resource settings. *Frontiers in Plant Science*, 17. https://doi.org/10.3389/fpls.2026.1812323
10. Yu, Y., Wu, X., Yu, P., et al. (2025). Location-guided lesions representation learning via image generation for assessing plant leaf diseases severity. *Plant Phenomics*, 7, 100058. https://doi.org/10.1016/j.plaphe.2025.100058
11. Chen, L., Wu, Y., Meng, Y., et al. (2026). A lightweight plant disease detection model for long-tailed agricultural scenarios. *Plants*, 15, 1206. https://doi.org/10.3390/plants15081206 (Q1/Q2 según categoría)
12. Yoon, M., & Lee, Y. (2025). Novel augmentation techniques using diffusion models for green wall plant health classification. *Computers in Biology and Medicine*, 189, 109899. https://doi.org/10.1016/j.compbiomed.2025.109899
13. Ahmad, A., Saraswat, D., & El Gamal, A. (2023). A survey on using deep learning techniques for plant disease diagnosis and recommendations for development of appropriate tools. *Smart Agricultural Technology*, 3, 100083. https://doi.org/10.1016/j.atech.2022.100083 (Q1/Q2)

### arXiv y preprints

14. Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health. arXiv:1511.08060
15. Cao, K., Wei, C., Gaidon, A., et al. (2019). Learning imbalanced datasets with label-distribution-aware margin loss. arXiv:1906.07413
16. Nazki, H., Yoon, S., Fuentes, A., et al. (2019). Unsupervised image translation using adversarial networks for improved plant disease recognition. arXiv:1909.11915
17. Kang, B., Xie, S., Rohrbach, M., et al. (2019). Decoupling representation and classifier for long-tailed recognition. arXiv:1910.09217
18. Cap, Q. H., Uga, H., Kagiwada, S., et al. (2020). LeafGAN: an effective data augmentation method for practical plant disease diagnosis. arXiv:2002.10100
19. Menon, A. K., Jayasumana, S., Rawat, A. S., et al. (2020). Long-tail learning via logit adjustment. arXiv:2007.07314
20. Zhang, Y., Kang, B., Hooi, B., et al. (2021). Deep long-tailed learning: a survey. arXiv:2110.04596
21. Benfenati, A., Bolzi, D., Causin, P., et al. (2021). A deep learning generative model approach for image synthesis of plant leaves. arXiv:2111.03388
22. Olaniyi, E., Chen, D., Lu, Y., et al. (2022). Generative adversarial networks for image augmentation in agriculture: a systematic review. arXiv:2204.04707
23. Noyan, M. A. (2022). Uncovering bias in the PlantVillage dataset. arXiv:2206.04374
24. Mikołajczyk, A., Majchrowska, S., & Carrasco Limeros, S. (2022). The (de)biasing effect of GAN-based augmentation methods on skin lesion images. arXiv:2206.15182
25. Krosney, A. E., Sotoodeh, P., Henry, C. J., et al. (2022). Inside out: transforming images of lab-grown plants for machine learning applications in agriculture. arXiv:2211.02972
26. Xu, M., Kim, H., Yang, J., et al. (2023). Embrace limited and imperfect training datasets: opportunities and challenges in plant disease recognition using deep learning. arXiv:2305.11533
27. Shin, J., Kang, M., & Park, J. (2023). Fill-up: balancing long-tailed data with generative models. arXiv:2306.07200
28. Lopes, F. A., Sagan, V., & Esposito, F. (2023). PlantPlotGAN: a physics-informed generative adversarial network for plant disease prediction. arXiv:2310.18268
29. Xu, M., Park, J. E., Lee, J., et al. (2023). Plant disease recognition datasets in the age of deep learning: challenges and opportunities. arXiv:2312.07905
30. Jayasumana, S., Ramalingam, S., Veit, A., et al. (2023). Rethinking FID: towards a better evaluation metric for image generation. arXiv:2401.09603
31. Saleem, N., Balu, A., Jubery, T. Z., et al. (2024). Class-specific data augmentation for plant stress classification. arXiv:2406.13081
32. Zhang, C., Almpanidis, G., Fan, G., et al. (2024). A systematic review on long-tailed learning. arXiv:2408.00483
33. Zhang, Z., Liang, X., Feng, M., et al. (2024). Will the inclusion of generated data amplify bias across generations in future image classification models? arXiv:2410.10160
34. Heschl, A., Murillo, M., Najafian, K., et al. (2024). SynthSet: generative diffusion model for semantic segmentation in precision agriculture. arXiv:2411.03505
35. Wu, Y., Liu, F., Yilmaz, R., et al. (2025). A pragmatic note on evaluating generative models with Fréchet Inception Distance for retinal image synthesis. arXiv:2502.17160
36. Ranario, E., Lundqvist, L., Yun, H., et al. (2025). AGILE: a diffusion-based attention-guided image and label translation for efficient cross-domain plant trait identification. arXiv:2503.22019
37. Hu, X., Chen, H., Duan, Q., et al. (2025). A comprehensive review of diffusion models in smart agriculture. arXiv:2507.18376
38. Nogami, T., Kagiwada, S., & Iyatomi, H. (2025). Robust plant disease diagnosis with few target-domain samples. arXiv:2510.12909
39. Benabbas, W., Brahimi, M., Akhrouf, S., et al. (2025). Rethinking plant disease diagnosis: bridging the academic-practical gap with vision transformers and zero-shot learning. arXiv:2511.18989
40. Tan, D., Beck, M., Bidinosti, C. P., et al. (2025). Generative diffusion models for agricultural AI: plant image generation, indoor-to-outdoor translation, and expert preference alignment. arXiv:2512.19632
41. Xiang, S., Burridge, J., Liu, S., et al. (2026). SPROUT: a scalable diffusion foundation model for multi-crop plant phenotyping. arXiv:2603.27519
42. Jiang, J., Subedar, M., & Tickoo, O. (2026). Synthetic data generation for long-tail medical image classification: a case study in skin lesions. arXiv:2605.03221
43. Dushenev, D., Karpov, N., Zinovjev, D., et al. (2026). Few-shot synthetic data generation with diffusion models for downstream vision tasks. arXiv:2605.11898
44. Abrar, S., Mandal, S., Yasir, A. A., et al. (2026). An ensemble deep learning approach for reliable and scalable lemon leaf disease classification. arXiv:2606.14871
45. Saeidan, A. (2026). Few-shot hyperspectral aphid detection via FastGAN synthetic data generation, transformer-based classification and explainable AI. arXiv:2606.21267
46. Ma, Z., Lyu, P., & Zhang, A. R. (2026). When does synthetic data augmentation improve score-based imbalanced classification? arXiv:2606.26053
47. Chen, H. (2026). What FID hides: detecting, ranking, and diagnosing deviations in generative evaluation. arXiv:2608.24881
48. Hilal, A., Sofi, S. A., & Goel, N. (2026). A data-centric review of plant disease datasets. arXiv:2610.07087
49. El Akhal, H., Waga, A., Ben Yahya, A., et al. (2026). Enhancing deep learning model performance through data generation strategies: classification of olive tree diseases. arXiv:2610.35984
50. Molhi, M., Gupta, N., & Algumaei, A. (2026). Background bias assessment and mitigation in plant disease detection using EfficientNet-B0 with image processing. arXiv:2611.00049
51. Kumarasinghe, A., Bui, V., & Ghanbarzadeh, R. (2026). Evaluating synthetic skin lesion images for classifier training: a safety-aware algorithm. arXiv:2611.02437

53. Brooks, T., Mildenhall, B., Xue, T., et al. (2019). Unprocessing images for learned raw denoising. arXiv:1811.11127
54. Zamir, S. W., Arora, A., Khan, S., et al. (2020). CycleISP: real image restoration via improved data synthesis. arXiv:2003.07761
55. Yoshimura, M., Otsuka, J., Irie, A., et al. (2022). Rawgment: noise-accounted RAW augmentation enables recognition in a wide variety of environments. arXiv:2210.16046
56. Perevozchikov, G., Mehta, N., Afifi, M., et al. (2024). Rawformer: unpaired raw-to-raw translation for learnable camera ISPs. arXiv:2404.10700
57. Kim, W., Kim, G., Lee, J., et al. (2023). ParamISP: learned forward and inverse ISPs using camera parameters. arXiv:2312.13313

### Dataset

52. LLD — Lemon Leaf Dataset, v1 (2026). 1.863 imágenes, 11 clases, 5 campañas, 2 fincas, CC BY 4.0. Repositorio local `Lemon/`, README con metadatos de 32 columnas, splits 70/15/15 y 5-fold.
