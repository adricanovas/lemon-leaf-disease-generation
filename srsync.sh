#!/usr/bin/env bash
# srsync.sh — Sincroniza este proyecto con el clúster Slurm (ANTS).
#
#   ./srsync.sh push [--dry-run]   espeja el proyecto al clúster (rsync --delete)
#   ./srsync.sh pull [RUTA...]     trae PULL_PATHS (o RUTA...) del clúster
#   ./srsync.sh status             cola de Slurm del usuario
#   ./srsync.sh logs [N]           cola de los N .out más recientes de ~/output (3)
#   ./srsync.sh remote CMD...      ejecuta CMD en el directorio remoto del proyecto
#
# OJO: los CSV que produce el clúster están en PROTECT (ver abajo). Si añades un
# probe nuevo, añade su patrón de salida ahí ANTES de lanzarlo, o el siguiente
# `push --delete` borrará del clúster lo que no exista en local.
set -euo pipefail

LOCAL_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT=${PROJECT:-$(basename "$LOCAL_DIR")}
REMOTE_HOST=${REMOTE_HOST:-execution}
REMOTE_DIR=${REMOTE_DIR:-/slurm/home/adriancr/$PROJECT}

RSYNC=(rsync -az --info=stats1,progress0 --human-readable)

# === AJUSTA POR PROYECTO ===
# Salidas que SOLO produce el clúster: ni se suben ni se borran con --delete.
# (masks/ son 1.863 PNG de SAM; results/figures/*.png son los montajes de control.)
# (results/tables también es entrada: jpeg_quality.csv lo necesita zero_pixel_probe.)
PROTECT=( '/logs/*.out' '/logs/*.err' '/masks/' '/results/figures/*.png'
          '/gen/'
          '/results/tables/zero_pixel*' '/results/tables/note_probe*'
          '/results/tables/note_boxes.csv' '/results/tables/note_cnn*'
          '/results/tables/leaf_background*' '/results/tables/segmentation_stats.csv'
          '/results/tables/synth_eval*' '/results/tables/dose_*'
          '/results/tables/baseline_*' '/results/tables/dbg_*'
          '/results/tables/note_masked*' '/results/tables/ctrl_*'
          '/results/preds_*' '/results/preds/' )
PULL_PATHS=( results/tables results/preds logs )
# ============================

EXCLUDES=( '.git/' '.venv*/' '.idea/' '.claude/' '__pycache__/' '*.pyc'
           '.ipynb_checkpoints/' 'node_modules/' '.DS_Store' 'citrus_dataset_raw.zip'
           'gen/cache/' )   # la caché a 224 px se reconstruye en el nodo; no viaja

remote() { ssh -o BatchMode=yes "$REMOTE_HOST" "cd '$REMOTE_DIR' && $*"; }

push() {
  local dry=() exc=() e
  [[ "${1:-}" == "--dry-run" ]] && dry=(--dry-run --itemize-changes)
  ssh -o BatchMode=yes "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"
  for e in "${EXCLUDES[@]}" "${PROTECT[@]}"; do exc+=(--exclude "$e"); done
  "${RSYNC[@]}" --delete ${dry[@]+"${dry[@]}"} "${exc[@]}" \
    "$LOCAL_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"
}

pull() {
  local rutas=("$@") ruta
  [[ ${#rutas[@]} -eq 0 ]] && rutas=("${PULL_PATHS[@]}")
  for ruta in "${rutas[@]}"; do
    case "$ruta" in
      /*|..|../*|*/..|*/../*|*"'"*) echo "Ruta inválida: $ruta" >&2; exit 1 ;;
    esac
    if ssh -o BatchMode=yes "$REMOTE_HOST" "test -d '$REMOTE_DIR/$ruta'"; then
      mkdir -p "$LOCAL_DIR/$ruta"
      "${RSYNC[@]}" "$REMOTE_HOST:$REMOTE_DIR/$ruta/" "$LOCAL_DIR/$ruta/"
    else
      mkdir -p "$LOCAL_DIR/$(dirname "$ruta")"
      "${RSYNC[@]}" "$REMOTE_HOST:$REMOTE_DIR/$ruta" "$LOCAL_DIR/$ruta"
    fi
  done
}

status() {
  ssh -o BatchMode=yes "$REMOTE_HOST" \
    "squeue -u \$USER -o '%.18i %.22j %.8T %.10M %.12P %R' | head -40"
}

logs() {
  local n=${1:-3}
  [[ "$n" =~ ^[0-9]+$ ]] || { echo "N inválido: $n" >&2; exit 1; }
  ssh -o BatchMode=yes "$REMOTE_HOST" \
    "ls -t /slurm/home/\$USER/output/*.out 2>/dev/null | head -$n | xargs -r -I{} sh -c 'echo == {}; tail -n 20 {}'"
}

case ${1:-} in
  push)   push "${2:-}" ;;
  pull)   shift; pull "$@" ;;
  status) status ;;
  logs)   logs "${2:-3}" ;;
  remote) shift; remote "$*" ;;
  *)      sed -n '2,12p' "$0"; exit 1 ;;
esac
