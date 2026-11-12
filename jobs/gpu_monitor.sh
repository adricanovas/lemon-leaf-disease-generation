#!/usr/bin/env bash
# Muestrea la GPU cada 2 s mientras corre el job, para poder demostrar (no suponer) que
# la GPU solicitada se usa. Escribe un CSV con ts,util,mem,potencia,reloj.
#   bash jobs/gpu_monitor.sh logs/gpu-<jobid>.csv &
#   ... al final: python3 src/gen/gpu_report.py logs/gpu-<jobid>.csv
set -u
OUTCSV=${1:?falta el CSV de salida}
mkdir -p "$(dirname "$OUTCSV")"
echo "ts,util_gpu,mem_used_mib,mem_total_mib,power_w,sm_mhz" > "$OUTCSV"
while true; do
  line=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw,clocks.sm \
         --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "${line:-}" ]; then
    echo "$(date +%s),$line" >> "$OUTCSV"
  fi
  sleep 2
done
