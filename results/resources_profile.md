# Perfil de recursos del experimento de síntesis (medido, no estimado)

Job de perfilado 35713/35714, partición `gpuMin`, 1 × NVIDIA L4, 4 CPU, 12 GB RAM,
muestreo de `nvidia-smi` cada 2 s (`jobs/gpu_monitor.sh`, resumen en `src/gen/gpu_report.py`).

## Medido

| Magnitud | Valor | Fuente |
|---|---|---|
| VRAM pico | 9.904 MiB de 23.034 (43 %) | `logs/gpu-35714.csv` |
| RAM del host pico (MaxRSS) | 2,8 GB de 12 GB pedidos | `sacct -j 35714` |
| Utilización GPU mediana | **0 %**; media 28 %; p95 100 % | `logs/gpu-35714.csv` |
| Tiempo con GPU < 10 % | **69 %** de las muestras | `logs/gpu-35714.csv` |
| Potencia mediana | 16 W (p95 72 W) | `logs/gpu-35714.csv` |
| Throughput | 732 img/s (bs 64), 650 (bs 128), 557 (bs 256) | `profile_bs*.csv` |
| Coste de cargar los reales sin caché | 155 s por job | log del job |
| Coste con caché (`.npz` a 224 px) | ~2 s | log del job (2m55 → 28 s) |
| Entrenamiento completo (1500 imgs, 3 épocas) | 8-10 s | `t_train_s` |

## Lectura

- La GPU **no** es el cuello de botella: está parada dos tercios del tiempo porque el
  trabajo real son 8-10 s por entrenamiento y el resto es Python, indexado de tensores y
  arranque. Pedir una H100 para esto (billing 41/h con 8 CPU y 32 GB) era tirar dinero:
  en la L4 (billing 17/h con 4 CPU y 12 GB) el mismo entrenamiento tarda lo mismo.
- `--mem`: 2,8 GB reales frente a 32 GB pedidos antes. Con la caché mapeada, 8 GB dan
  margen de sobra.
- `--cpus`: 4 es suficiente; el proceso es de un hilo y la aumentación ya va en GPU.
- `bs`: 64 es el mejor en L4 (732 img/s); 256 empeora por el workspace de cuDNN.
- El ahorro grande no es la partición, es la caché: 155 s por job × N jobs. Con caché,
  un job de 30 s hace lo que antes costaba 3 min.

## Decisión de dimensionado para el barrido

Un solo job por bloque en `gpuMin` (1 L4, 4 CPU, 8 GB, 60 min) en vez de 12 jobs en
`gpuUltra`. Coste estimado del barrido completo: ~2 h de 2 L4 ≈ 24-32 billing-h, frente a
los ~30 billing-h que se fueron hoy sólo en el intento fallido y el perfilado en H100.
