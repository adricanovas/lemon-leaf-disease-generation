#!/usr/bin/env bash
# Resuelve (familia, índice de array) -> argumentos de eval_synthetic y lanza UNA tarea.
# Toda la lógica del barrido vive aquí para que los tres .sbatch sólo pongan los recursos.
#
#   run_task.sh cotonet_loco    $SLURM_ARRAY_TASK_ID   # 25 tareas: 5 armas x 5 folds
#   run_task.sh cotonet_random5 $SLURM_ARRAY_TASK_ID   #  5 tareas: 1 por arma
#   run_task.sh cola_loco       $SLURM_ARRAY_TASK_ID   # 24 tareas: (clase, arma, fold)
#   run_task.sh controls_c5     $SLURM_ARRAY_TASK_ID   #  3 tareas: controles del montaje
#   run_task.sh cotonet_v2      $SLURM_ARRAY_TASK_ID   #  7 tareas: difusión con LoRA real
#
# Cada tarea escribe su propio CSV (`--out`), porque dos pandas escribiendo el mismo
# fichero a la vez lo dejan a medias.
set -euo pipefail

FAMILIA=${1:?falta la familia}
IDX=${2:?falta el índice}
EPOCHS=${LLD_EPOCHS:-6}
SEEDS=${LLD_SEEDS:-42 43 44 45 46 47 48 49 50 51}
BS=${LLD_BS:-64}
PY=${PY:-$HOME/envs/jupyter-gpu/bin/python}

DIR_CROPS=gen/samples/cotonet/png
DIR_FRAMES=gen/samples/frames_cotonet/png
DIR_FRAMES3K=gen/samples/frames_cotonet_3k/png
DIR_INPAINT=gen/samples/inpaint_cotonet/png
DIR_COPY=gen/samples/copypaste_cotonet/png

ARGS=( --epochs "$EPOCHS" --seeds $SEEDS --bs "$BS" --profile --cache-prefix gen/cache/lld224 )

case "$FAMILIA" in
  cotonet_loco)
    # 5 armas x 5 folds; dosis completa sólo en C5 (único fold con Cotonet en test)
    ARM=( crops frames frames3k inpaint copypaste )
    FOLD=( C1 C2 C3 C4 C5 )
    a=${ARM[$((IDX / 5))]}
    f=${FOLD[$((IDX % 5))]}
    case "$a" in
      crops)     DIR=$DIR_CROPS ;;
      frames)    DIR=$DIR_FRAMES ;;
      frames3k)  DIR=$DIR_FRAMES3K ;;
      inpaint)   DIR=$DIR_INPAINT ;;
      copypaste) DIR=$DIR_COPY ;;
    esac
    if [ "$f" = C5 ]; then RATIOS="0 0.25 0.5 1 2 4"; else RATIOS="0 1"; fi
    ARGS+=( --target Cotonet --arm synth --synth "$DIR" --protocol loco
            --campaigns "$f" --ratios $RATIOS
            --out "results/tables/dose_${a}_Cotonet_${f}.csv" )
    ;;
  cotonet_crops_loco)
    # La difusión de recortes sólo es comparable si los reales también son recortes: si el
    # train mezcla frames reales con recortes sintéticos, el sintético es un atípico de
    # dominio y el resultado mide eso, no la calidad del generador.
    FOLD=( C1 C2 C3 C4 C5 )
    f=${FOLD[$IDX]}
    if [ "$f" = C5 ]; then RATIOS="0 0.25 0.5 1 2 4"; else RATIOS="0 1"; fi
    ARGS+=( --target Cotonet --arm synth --synth "$DIR_CROPS" --real-crops gen/data/lld_all/images
            --protocol loco --campaigns "$f" --ratios $RATIOS
            --out "results/tables/dose_cropsreal_Cotonet_${f}.csv" )
    ;;
  cotonet_random5)
    # el protocolo de la literatura: 5-fold estratificado, ratios 0 y 1
    # sólo tres armas: la difusión de encuadre completo ya salió peor en LOCO y en
    # 5-fold aleatorio todo satura, así que aquí no aporta gastar 10 semillas más
    ARM=( crops inpaint copypaste )
    a=${ARM[$IDX]}
    case "$a" in
      crops)     DIR=$DIR_CROPS ;;
      inpaint)   DIR=$DIR_INPAINT ;;
      copypaste) DIR=$DIR_COPY ;;
    esac
    ARGS+=( --target Cotonet --arm synth --synth "$DIR" --protocol random5
            --ratios 0 1 --out "results/tables/dose_${a}_Cotonet_random5.csv" )
    ;;
  cola_loco)
    # LeafMiner (5 folds) y Aphid (3 folds) x 3 armas
    CLASE=( LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner
            LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner
            Aphid Aphid Aphid Aphid Aphid Aphid Aphid Aphid Aphid )
    FOLD=(  C1 C2 C3 C4 C5   C1 C2 C3 C4 C5   C1 C2 C3 C4 C5
            C1 C2 C3   C1 C2 C3   C1 C2 C3 )
    ARM=(   copypaste copypaste copypaste copypaste copypaste
            repeat repeat repeat repeat repeat
            mixup mixup mixup mixup mixup
            copypaste copypaste copypaste repeat repeat repeat mixup mixup mixup )
    c=${CLASE[$IDX]}
    f=${FOLD[$IDX]}
    a=${ARM[$IDX]}
    case "$a" in
      copypaste)  # sin fuga: cada fold usa su propio directorio de donantes
        ARGS+=( --target "$c" --arm synth --synth-tag copypaste --synth-per-fold
                --protocol loco --campaigns "$f" --ratios 0 0.5 1 2
                --out "results/tables/dose_copypaste_${c}_${f}.csv" ) ;;
      repeat)
        ARGS+=( --target "$c" --arm repeat --protocol loco --campaigns "$f"
                --ratios 0 0.5 1 2 --out "results/tables/dose_repeat_${c}_${f}.csv" ) ;;
      mixup)
        ARGS+=( --target "$c" --arm mixup --mixup-alpha 0.4 --protocol loco
                --campaigns "$f" --ratios 1
                --out "results/tables/dose_mixup_${c}_${f}.csv" ) ;;
    esac
    ;;
  controls_c5)
    # Controles del montaje (revisión 2026-11-11), LOCO C5, r=0 y r=1, 10 semillas, con
    # predicciones por imagen de TODAS las semillas para medir falsos positivos por clase.
    #   0 copiar-pegar real de Cotonet   (rehace la fila principal, ahora con preds)
    #   1 montaje de CLASE EQUIVOCADA    (hojas de Thrips de C5, mismo collage, etiqueta Cotonet)
    #   2 inpainting                     (rehace la fila principal, ahora con preds)
    ARM=( copypaste wrongclass inpaint )
    a=${ARM[$IDX]}
    case "$a" in
      copypaste)  DIR=$DIR_COPY ;;
      wrongclass) DIR=gen/samples/copypaste_wrongclass_thrips_c5/png ;;
      inpaint)    DIR=$DIR_INPAINT ;;
    esac
    ARGS+=( --target Cotonet --arm synth --synth "$DIR" --protocol loco --campaigns C5
            --ratios 0 1 --dump-preds --dump-all-seeds
            --out "results/tables/ctrl_${a}_Cotonet_C5.csv" )
    ;;
  cotonet_v2)
    # Re-evaluación de las armas de difusión con el LoRA cargado de verdad (2026-11-11; las
    # tandas anteriores muestrearon SDXL base, ver src/gen/lora_util.py). 7 tareas:
    #   0-4 LOCO C5, dosis completa: crops, frames, frames3k, inpaint, cropsreal
    #   5-6 5-fold aleatorio, r=0/1: crops, inpaint
    ARM=( crops frames frames3k inpaint cropsreal crops inpaint )
    a=${ARM[$IDX]}
    case "$a" in
      crops|cropsreal) DIR=gen/samples/cotonet_v2/png ;;
      frames)          DIR=gen/samples/frames_cotonet_v2/png ;;
      frames3k)        DIR=gen/samples/frames_cotonet_3k_v2/png ;;
      inpaint)         DIR=gen/samples/inpaint_cotonet_v2/png ;;
    esac
    if [ "$IDX" -le 4 ]; then
      ARGS+=( --target Cotonet --arm synth --synth "$DIR" --protocol loco --campaigns C5
              --ratios 0 0.25 0.5 1 2 4 --dump-preds --dump-all-seeds
              --out "results/tables/dose_${a}_Cotonet_C5.csv" )
      [ "$a" = cropsreal ] && ARGS+=( --real-crops gen/data/lld_all/images )
    else
      ARGS+=( --target Cotonet --arm synth --synth "$DIR" --protocol random5 --ratios 0 1
              --out "results/tables/dose_${a}_Cotonet_random5.csv" )
    fi
    ;;
  *) echo "familia desconocida: $FAMILIA" >&2; exit 2 ;;
esac

echo "[$(date -Is)] familia=$FAMILIA idx=$IDX task=${SLURM_ARRAY_TASK_ID:-?}"
echo "  ${ARGS[*]}"
"$PY" src/gen/eval_synthetic.py "${ARGS[@]}"
