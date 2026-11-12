# Evaluación del barrido de síntesis (10 semillas)

Pareado por semilla (y por fold cuando hay varios). `diff` = arma − línea base,
IC 95 % bootstrap de la diferencia media; `d` = Cohen pareado; p de Wilcoxon
corregido con Holm dentro de cada tabla. Mínimo p alcanzable con n=10: 0,002.

## Cotonet, LOCO C5 (r = 1)

| arma | Δ accuracy | Δ recall Cotonet |
| :--- | :--- | :--- |
| copiar-pegar hojas reales | +0.549 [+0.496, +0.593] | d=+6.6 | 0.0020 | 10/10 | +0.949 [+0.897, +0.983] | d=+12.4 | 0.0020 | 10/10 (p_Holm=0.012) |
| difusión (encuadre completo) | +0.482 [+0.454, +0.509] | d=+10.2 | 0.0020 | 10/10 | +1.000 [+1.000, +1.000] | d=+nan | 0.0020 | 10/10 (p_Holm=0.012) |
| difusión (encuadre, 3k pasos) | +0.493 [+0.464, +0.518] | d=+10.7 | 0.0020 | 10/10 | +1.000 [+1.000, +1.000] | d=+nan | 0.0020 | 10/10 (p_Holm=0.012) |
| difusión (recortes de hoja) | +0.296 [+0.190, +0.400] | d=+1.6 | 0.0020 | 10/10 | +0.568 [+0.410, +0.718] | d=+2.1 | 0.0020 | 10/10 (p_Holm=0.012) |
| difusión (recortes, reales recortados) | +0.533 [+0.461, +0.600] | d=+4.4 | 0.0020 | 10/10 | +0.700 [+0.590, +0.793] | d=+4.0 | 0.0020 | 10/10 (p_Holm=0.012) |
| inpainting (fondo real) | +0.493 [+0.449, +0.531] | d=+7.1 | 0.0020 | 10/10 | +0.960 [+0.914, +0.989] | d=+13.7 | 0.0020 | 10/10 (p_Holm=0.012) |

## Dosis en Cotonet C5 (cada ratio contra r=0, recall de Cotonet)

| arma | r=0.25 | r=0.5 | r=1.0 | r=2.0 | r=4.0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| copiar-pegar hojas reales | +0.84 (d=+5.4) | +0.95 (d=+25.3) | +0.95 (d=+12.4) | +0.95 (d=+15.6) | +0.95 (d=+12.9) |
| difusión (encuadre completo) | +1.00 (d=+266.3) | +1.00 (d=+nan) | +1.00 (d=+nan) | +1.00 (d=+nan) | +1.00 (d=+nan) |
| difusión (encuadre, 3k pasos) | +1.00 (d=+177.4) | +1.00 (d=+nan) | +1.00 (d=+nan) | +1.00 (d=+nan) | +1.00 (d=+nan) |
| difusión (recortes de hoja) | +0.41 (d=+1.3) | +0.66 (d=+5.0) | +0.57 (d=+2.1) | +0.60 (d=+2.4) | +0.60 (d=+2.7) |
| difusión (recortes, reales recortados) | +0.66 (d=+6.2) | +0.71 (d=+7.7) | +0.70 (d=+4.0) | +0.68 (d=+3.9) | +0.70 (d=+4.1) |
| inpainting (fondo real) | +0.90 (d=+8.0) | +0.98 (d=+64.9) | +0.96 (d=+13.7) | +0.96 (d=+11.7) | +0.95 (d=+10.6) |

## Clases de la cola, LOCO, r=1 contra r=0 (pareado por fold y semilla)

| clase | arma | Δ accuracy | Δ recall objetivo | r=0 → r=1 (recall) |
| :--- | :--- | :--- | :--- | ---: |
| LeafMiner | copiar-pegar hojas reales | +0.013 [-0.012, +0.039] | d=+0.1 | 0.6958 | 24/50 | +0.169 [+0.095, +0.242] | d=+0.6 | 0.0001 | 36/50 | 0.459 → 0.628 (p_Holm=0.000) |
| LeafMiner | mixup | +0.009 [-0.013, +0.032] | d=+0.1 | 0.7501 | 27/50 | -0.121 [-0.177, -0.065] | d=-0.6 | 0.0001 | 12/50 | 0.459 → 0.338 (p_Holm=0.000) |
| LeafMiner | remuestreo de reales | +0.020 [-0.003, +0.044] | d=+0.2 | 0.0572 | 32/50 | +0.011 [-0.047, +0.066] | d=+0.1 | 0.5500 | 23/50 | 0.459 → 0.470 (p_Holm=0.550) |
| Aphid | copiar-pegar hojas reales | -0.053 [-0.092, -0.013] | d=-0.5 | 0.0218 | 9/30 | +0.368 [+0.234, +0.506] | d=+1.0 | 0.0001 | 24/30 | 0.316 → 0.684 (p_Holm=0.000) |
| Aphid | mixup | -0.015 [-0.045, +0.018] | d=-0.2 | 0.1746 | 11/30 | -0.030 [-0.135, +0.074] | d=-0.1 | 0.4174 | 11/30 | 0.316 → 0.287 (p_Holm=0.835) |
| Aphid | remuestreo de reales | -0.007 [-0.049, +0.034] | d=-0.1 | 0.8130 | 13/30 | +0.022 [-0.064, +0.110] | d=+0.1 | 0.7071 | 12/30 | 0.316 → 0.338 (p_Holm=0.835) |

## Precio de inyectar una clase que el test no contiene (Cotonet en C1-C4)

| arma | fold | accuracy r=0 | r=1 | Δ |
| :--- | :--- | ---: | ---: | ---: |
| copiar-pegar hojas reales | C1 | 0.253 | 0.278 | +0.025 |
| copiar-pegar hojas reales | C2 | 0.526 | 0.103 | -0.423 |
| copiar-pegar hojas reales | C3 | 0.337 | 0.034 | -0.303 |
| copiar-pegar hojas reales | C4 | 0.442 | 0.392 | -0.050 |
| inpainting (fondo real) | C1 | 0.241 | 0.222 | -0.020 |
| inpainting (fondo real) | C2 | 0.526 | 0.081 | -0.445 |
| inpainting (fondo real) | C3 | 0.341 | 0.033 | -0.307 |
| inpainting (fondo real) | C4 | 0.448 | 0.396 | -0.053 |

## El protocolo de la literatura no distingue nada (5-fold aleatorio, Cotonet)

| arma | accuracy r=0 | accuracy r=1 | Δ |
| :--- | ---: | ---: | ---: |
| copiar-pegar hojas reales | 0.960 | 0.960 | -0.000 |
| difusión (recortes de hoja) | 0.960 | 0.959 | -0.001 |
| inpainting (fondo real) | 0.960 | 0.957 | -0.002 |

## Variabilidad entre semillas (Cotonet C5, recall, r=1)

| arma | min | mediana | max | rango |
| :--- | ---: | ---: | ---: | ---: |
| copiar-pegar hojas reales | 0.742 | 0.976 | 0.996 | 0.253 |
| difusión (encuadre completo) | 1.000 | 1.000 | 1.000 | 0.000 |
| difusión (encuadre, 3k pasos) | 1.000 | 1.000 | 1.000 | 0.000 |
| difusión (recortes de hoja) | 0.160 | 0.576 | 0.898 | 0.738 |
| difusión (recortes, reales recortados) | 0.326 | 0.730 | 0.888 | 0.562 |
| inpainting (fondo real) | 0.769 | 0.982 | 1.000 | 0.231 |
