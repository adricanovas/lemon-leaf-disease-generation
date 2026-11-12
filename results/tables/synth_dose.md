# Dosis-respuesta de síntesis — lectura principal

Protocolo LOCO, ratio 1 (tantas sintéticas como reales de la clase en train),
media ± sd sobre 10 semillas. Sólo folds con la clase objetivo en test.

## Cotonet

| arma | fold | acc | macro-F1 | recall objetivo |
| :--- | :--- | ---: | ---: | ---: |
| difusión (recortes, reales recortados) | loco:C5 | 0.683 ± 0.104 | 0.662 ± 0.080 | 0.700 ± 0.177 |
| difusión (recortes de hoja) | loco:C5 | 0.446 ± 0.180 | 0.476 ± 0.102 | 0.568 ± 0.266 |
| difusión (encuadre completo) | loco:C5 | 0.632 ± 0.002 | 0.504 ± 0.032 | 1.000 ± 0.000 |
| difusión (encuadre, 3k pasos) | loco:C5 | 0.643 ± 0.024 | 0.509 ± 0.058 | 1.000 ± 0.000 |
| inpainting (fondo real) | loco:C5 | 0.643 ± 0.040 | 0.486 ± 0.072 | 0.960 ± 0.070 |
| copiar-pegar hojas reales | loco:C5 | 0.699 ± 0.071 | 0.528 ± 0.079 | 0.949 ± 0.077 |

Dosis completa (recall de Cotonet por ratio, LOCO):

| arma | r=0.0 | r=0.25 | r=0.5 | r=1.0 | r=2.0 | r=4.0 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| copiar-pegar hojas reales | 0.000 | 0.844 | 0.951 | 0.949 | 0.950 | 0.950 |
| difusión (encuadre completo) | 0.000 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 |
| difusión (encuadre, 3k pasos) | 0.000 | 0.997 | 1.000 | 1.000 | 1.000 | 1.000 |
| difusión (recortes de hoja) | 0.000 | 0.410 | 0.655 | 0.568 | 0.596 | 0.604 |
| difusión (recortes, reales recortados) | 0.000 | 0.657 | 0.706 | 0.700 | 0.681 | 0.697 |
| inpainting (fondo real) | 0.000 | 0.903 | 0.981 | 0.960 | 0.957 | 0.955 |

## LeafMiner

| arma | fold | acc | macro-F1 | recall objetivo |
| :--- | :--- | ---: | ---: | ---: |
| copiar-pegar hojas reales | loco:C1 | 0.320 ± 0.051 | 0.313 ± 0.051 | 0.527 ± 0.170 |
| copiar-pegar hojas reales | loco:C2 | 0.506 ± 0.088 | 0.207 ± 0.030 | 0.748 ± 0.091 |
| copiar-pegar hojas reales | loco:C3 | 0.343 ± 0.094 | 0.302 ± 0.077 | 0.787 ± 0.136 |
| copiar-pegar hojas reales | loco:C4 | 0.430 ± 0.027 | 0.284 ± 0.020 | 0.480 ± 0.286 |
| copiar-pegar hojas reales | loco:C5 | 0.120 ± 0.083 | 0.298 ± 0.098 | 0.600 ± 0.141 |
| remuestreo de reales | loco:C1 | 0.237 ± 0.058 | 0.247 ± 0.059 | 0.264 ± 0.189 |
| remuestreo de reales | loco:C2 | 0.530 ± 0.074 | 0.225 ± 0.035 | 0.752 ± 0.084 |
| remuestreo de reales | loco:C3 | 0.395 ± 0.139 | 0.339 ± 0.062 | 0.296 ± 0.142 |
| remuestreo de reales | loco:C4 | 0.449 ± 0.028 | 0.310 ± 0.044 | 0.520 ± 0.253 |
| remuestreo de reales | loco:C5 | 0.143 ± 0.083 | 0.333 ± 0.068 | 0.517 ± 0.123 |
| mixup | loco:C1 | 0.218 ± 0.062 | 0.194 ± 0.050 | 0.182 ± 0.129 |
| mixup | loco:C2 | 0.512 ± 0.087 | 0.200 ± 0.024 | 0.693 ± 0.127 |
| mixup | loco:C3 | 0.358 ± 0.120 | 0.300 ± 0.082 | 0.140 ± 0.121 |
| mixup | loco:C4 | 0.423 ± 0.019 | 0.287 ± 0.027 | 0.460 ± 0.299 |
| mixup | loco:C5 | 0.185 ± 0.071 | 0.335 ± 0.075 | 0.217 ± 0.137 |

Dosis completa (recall de LeafMiner por ratio, LOCO):

| arma | r=0.0 | r=0.5 | r=1.0 | r=2.0 |
| :--- | ---: | ---: | ---: | ---: |
| copiar-pegar hojas reales | 0.461 | 0.591 | 0.628 | 0.642 |
| mixup | - | - | 0.338 | - |
| remuestreo de reales | 0.457 | 0.436 | 0.470 | 0.462 |

## Aphid

| arma | fold | acc | macro-F1 | recall objetivo |
| :--- | :--- | ---: | ---: | ---: |
| copiar-pegar hojas reales | loco:C1 | 0.265 ± 0.061 | 0.281 ± 0.064 | 0.557 ± 0.171 |
| copiar-pegar hojas reales | loco:C2 | 0.491 ± 0.070 | 0.200 ± 0.024 | 0.501 ± 0.265 |
| copiar-pegar hojas reales | loco:C3 | 0.220 ± 0.099 | 0.283 ± 0.032 | 0.994 ± 0.012 |
| remuestreo de reales | loco:C1 | 0.249 ± 0.095 | 0.262 ± 0.098 | 0.357 ± 0.245 |
| remuestreo de reales | loco:C2 | 0.464 ± 0.082 | 0.204 ± 0.035 | 0.514 ± 0.168 |
| remuestreo de reales | loco:C3 | 0.402 ± 0.133 | 0.348 ± 0.080 | 0.144 ± 0.162 |
| mixup | loco:C1 | 0.224 ± 0.066 | 0.184 ± 0.045 | 0.400 ± 0.284 |
| mixup | loco:C2 | 0.512 ± 0.087 | 0.200 ± 0.034 | 0.362 ± 0.266 |
| mixup | loco:C3 | 0.353 ± 0.120 | 0.293 ± 0.066 | 0.097 ± 0.139 |

Dosis completa (recall de Aphid por ratio, LOCO):

| arma | r=0.0 | r=0.5 | r=1.0 | r=2.0 |
| :--- | ---: | ---: | ---: | ---: |
| copiar-pegar hojas reales | 0.306 | 0.718 | 0.684 | 0.661 |
| mixup | - | - | 0.287 | - |
| remuestreo de reales | 0.327 | 0.361 | 0.338 | 0.367 |

Nota: en las armas con el techo tocado, los ratios altos son el MISMO
entrenamiento repetido (el pool sintético se agota); la saturación no es
un efecto de dosis.

- copiar-pegar hojas reales / Cotonet / loco:C5: r=1 -> 448 y r=2 -> 448 sintéticas
- difusión (encuadre completo) / Cotonet / loco:C5: r=1 -> 450 y r=2 -> 450 sintéticas
- difusión (encuadre, 3k pasos) / Cotonet / loco:C5: r=1 -> 450 y r=2 -> 450 sintéticas
- difusión (recortes de hoja) / Cotonet / loco:C5: r=1 -> 448 y r=2 -> 448 sintéticas
- difusión (recortes, reales recortados) / Cotonet / loco:C5: r=1 -> 448 y r=2 -> 448 sintéticas
- inpainting (fondo real) / Cotonet / loco:C5: r=1 -> 448 y r=2 -> 448 sintéticas
- remuestreo de reales / Aphid / loco:C1: r=1 -> 124 y r=2 -> 124 sintéticas
- remuestreo de reales / Aphid / loco:C2: r=1 -> 43 y r=2 -> 43 sintéticas
- remuestreo de reales / Aphid / loco:C3: r=1 -> 95 y r=2 -> 95 sintéticas
- remuestreo de reales / LeafMiner / loco:C1: r=1 -> 93 y r=2 -> 93 sintéticas
- remuestreo de reales / LeafMiner / loco:C2: r=1 -> 75 y r=2 -> 75 sintéticas
- remuestreo de reales / LeafMiner / loco:C3: r=1 -> 51 y r=2 -> 51 sintéticas
- remuestreo de reales / LeafMiner / loco:C4: r=1 -> 99 y r=2 -> 99 sintéticas
- remuestreo de reales / LeafMiner / loco:C5: r=1 -> 98 y r=2 -> 98 sintéticas

## Cuándo el sintético resta

Accuracy por fold LOCO con r=0 y r=1 (media de 10 semillas). Fold = campaña
que se saca del train; la clase objetivo sólo está en test en los folds
donde su recall aparece en la tabla anterior.

| clase | arma | fold | r=0 | r=1 |
| :--- | :--- | :--- | ---: | ---: |
| Aphid | copiar-pegar hojas reales | loco:C1 | 0.267 | 0.265 |
| Aphid | copiar-pegar hojas reales | loco:C2 | 0.516 | 0.491 |
| Aphid | copiar-pegar hojas reales | loco:C3 | 0.336 | 0.220 |
| Aphid | remuestreo de reales | loco:C1 | 0.257 | 0.249 |
| Aphid | remuestreo de reales | loco:C2 | 0.532 | 0.464 |
| Aphid | remuestreo de reales | loco:C3 | 0.362 | 0.401 |
| Cotonet | copiar-pegar hojas reales | loco:C1 | 0.253 | 0.278 |
| Cotonet | copiar-pegar hojas reales | loco:C2 | 0.526 | 0.103 |
| Cotonet | copiar-pegar hojas reales | loco:C3 | 0.337 | 0.034 |
| Cotonet | copiar-pegar hojas reales | loco:C4 | 0.442 | 0.392 |
| Cotonet | copiar-pegar hojas reales | loco:C5 | 0.132 | 0.699 |
| Cotonet | copiar-pegar hojas reales | random5 | 0.960 | 0.960 |
| Cotonet | difusión (encuadre completo) | loco:C1 | 0.245 | 0.218 |
| Cotonet | difusión (encuadre completo) | loco:C2 | 0.510 | 0.484 |
| Cotonet | difusión (encuadre completo) | loco:C3 | 0.335 | 0.283 |
| Cotonet | difusión (encuadre completo) | loco:C4 | 0.443 | 0.448 |
| Cotonet | difusión (encuadre completo) | loco:C5 | 0.125 | 0.632 |
| Cotonet | difusión (encuadre, 3k pasos) | loco:C1 | 0.243 | 0.216 |
| Cotonet | difusión (encuadre, 3k pasos) | loco:C2 | 0.524 | 0.477 |
| Cotonet | difusión (encuadre, 3k pasos) | loco:C3 | 0.337 | 0.278 |
| Cotonet | difusión (encuadre, 3k pasos) | loco:C4 | 0.442 | 0.447 |
| Cotonet | difusión (encuadre, 3k pasos) | loco:C5 | 0.126 | 0.643 |
| Cotonet | difusión (recortes de hoja) | loco:C1 | 0.257 | 0.208 |
| Cotonet | difusión (recortes de hoja) | loco:C2 | 0.512 | 0.528 |
| Cotonet | difusión (recortes de hoja) | loco:C3 | 0.361 | 0.312 |
| Cotonet | difusión (recortes de hoja) | loco:C4 | 0.445 | 0.456 |
| Cotonet | difusión (recortes de hoja) | loco:C5 | 0.124 | 0.446 |
| Cotonet | difusión (recortes de hoja) | random5 | 0.960 | 0.959 |
| Cotonet | difusión (recortes, reales recortados) | loco:C1 | 0.402 | 0.382 |
| Cotonet | difusión (recortes, reales recortados) | loco:C2 | 0.518 | 0.502 |
| Cotonet | difusión (recortes, reales recortados) | loco:C3 | 0.471 | 0.466 |
| Cotonet | difusión (recortes, reales recortados) | loco:C4 | 0.418 | 0.425 |
| Cotonet | difusión (recortes, reales recortados) | loco:C5 | 0.276 | 0.683 |
| Cotonet | inpainting (fondo real) | loco:C1 | 0.241 | 0.222 |
| Cotonet | inpainting (fondo real) | loco:C2 | 0.526 | 0.081 |
| Cotonet | inpainting (fondo real) | loco:C3 | 0.341 | 0.033 |
| Cotonet | inpainting (fondo real) | loco:C4 | 0.448 | 0.396 |
| Cotonet | inpainting (fondo real) | loco:C5 | 0.118 | 0.643 |
| Cotonet | inpainting (fondo real) | random5 | 0.960 | 0.957 |
| LeafMiner | copiar-pegar hojas reales | loco:C1 | 0.233 | 0.320 |
| LeafMiner | copiar-pegar hojas reales | loco:C2 | 0.523 | 0.506 |
| LeafMiner | copiar-pegar hojas reales | loco:C3 | 0.334 | 0.343 |
| LeafMiner | copiar-pegar hojas reales | loco:C4 | 0.445 | 0.430 |
| LeafMiner | copiar-pegar hojas reales | loco:C5 | 0.127 | 0.120 |
| LeafMiner | remuestreo de reales | loco:C1 | 0.237 | 0.237 |
| LeafMiner | remuestreo de reales | loco:C2 | 0.508 | 0.530 |
| LeafMiner | remuestreo de reales | loco:C3 | 0.336 | 0.395 |
| LeafMiner | remuestreo de reales | loco:C4 | 0.441 | 0.449 |
| LeafMiner | remuestreo de reales | loco:C5 | 0.120 | 0.144 |

