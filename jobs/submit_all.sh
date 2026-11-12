#!/usr/bin/env bash
# Encola los tres probes de una vez (cada uno 1 nodo, 2 CPU, 1 GB).
# Uso: bash jobs/submit_all.sh   (desde el repo, ya sincronizado al clúster)
set -euo pipefail
for j in zero_pixel note_probe leaf_background; do
  echo "== $j"
  sbatch "jobs/$j.sbatch"
done
