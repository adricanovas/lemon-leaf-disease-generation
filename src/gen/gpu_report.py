#!/usr/bin/env python3
"""Resume el CSV de `jobs/gpu_monitor.sh` y lo cruza con lo que Slurm facturó.

Sirve para responder con datos a dos preguntas: ¿la GPU pedida se usó de verdad?
¿cuánta memoria y CPU hicieron falta? Si la utilización mediana es baja, la partición
grande está mal pedida, no es que el job sea rápido.

Uso: python3 src/gen/gpu_report.py logs/gpu-<jobid>.csv
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("uso: gpu_report.py <csv del monitor>")
    f = Path(sys.argv[1])
    d = pd.read_csv(f)
    if not len(d):
        print(f"{f}: sin muestras (¿el job murió antes de arrancar?)")
        return
    span = d.ts.max() - d.ts.min()
    print(f"{f.name}: {len(d)} muestras en {span / 60:.1f} min")
    print(f"  GPU util   mediana {d.util_gpu.median():.0f} % | media {d.util_gpu.mean():.0f} % "
          f"| p95 {d.util_gpu.quantile(0.95):.0f} % | máx {d.util_gpu.max():.0f} %")
    print(f"  VRAM       pico {d.mem_used_mib.max():.0f} MiB de {d.mem_total_mib.max():.0f} MiB "
          f"({100 * d.mem_used_mib.max() / d.mem_total_mib.max():.0f} %)")
    if d.power_w.notna().any():
        print(f"  potencia   mediana {d.power_w.median():.0f} W | p95 {d.power_w.quantile(0.95):.0f} W")
    idle = (d.util_gpu < 10).mean() * 100
    print(f"  tiempo con GPU <10 %: {idle:.0f} % de las muestras")
    if idle > 30:
        print("  AVISO: más de un tercio del tiempo la GPU está parada; el cuello de botella")
        print("         es la CPU (decodificación, aumentación o envío de batches).")
    jobid = "".join(ch for ch in f.stem.split("_")[0] if ch.isdigit())
    if jobid:
        try:
            out = subprocess.run(
                ["sacct", "-j", jobid, "--format=JobID%14,JobName%12,Partition%10,Elapsed%9,"
                                      "MaxRSS%10,MaxVMSize%10,AllocTRES%6,ReqTRES%20",
                 "-X", "--noheader"], capture_output=True, text=True, check=True).stdout
            print("  sacct:", " / ".join(out.split()))
        except Exception as e:      # fuera del clúster o sin sacct
            print(f"  (sacct no disponible: {e})")


if __name__ == "__main__":
    main()
