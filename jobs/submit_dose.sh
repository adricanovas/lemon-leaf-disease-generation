#!/usr/bin/env bash
# Encola el cierre del eje de síntesis: dosis-respuesta completa, baselines no generativos
# (remuestreo real y mixup) y copiar-pegar sin fuga en las clases de la cola.
#
# Uso: bash jobs/submit_dose.sh          (desde el repo, ya sincronizado al clúster)
# Todo se parametriza por entorno y se lanza contra jobs/eval_arm.sbatch.
set -euo pipefail
cd "$(dirname "$0")/.."

LLD_SEEDS="42 43 44"
DOSE="0 0.25 0.5 1 2 4"     # dosis-respuesta completa (Cotonet: no hay real en 4 de 5 folds LOCO)
DOSE_Q="0 0.5 1 2 4"
COTONET=$PWD

lanza() {
  # lanza TARGET ARM OUT PROTO RATIOS [SYNDIR] [TAG] [CAMPAIGNS] [DEPEND] [NAME]
  LLD_TARGET=$1 LLD_ARM=$2 LLD_OUT=$3 LLD_PROTO=$4 LLD_RATIOS=$5
  LLD_SYNDIR=${6:-} LLD_TAG=${7:-} LLD_CAMPAIGNS=${8:-} DEP=${9:-} NAME=${10:-lld-evalsyn}
  export LLD_TARGET LLD_ARM LLD_OUT LLD_PROTO LLD_RATIOS LLD_SYNDIR LLD_TAG \
         LLD_CAMPAIGNS LLD_SEEDS
  local opts=( --job-name "$NAME" --export=ALL --parsable )
  [ -n "$DEP" ] && opts+=( --dependency=afterok:"$DEP" )
  sbatch "${opts[@]}" jobs/eval_arm.sbatch
}

echo "== 1/4 copiar-pegar sin fuga, una carpeta por fold LOCO (LeafMiner x5, Aphid x3)"
CP=$(sbatch --parsable jobs/copypaste_folds.sbatch)
echo "   array $CP"

echo "== 2/4 dosis-respuesta en Cotonet, LOCO C5, 3 semillas, ratios $DOSE"
lanza Cotonet synth results/tables/dose_copypaste_cotonet.csv loco "$DOSE" \
      gen/samples/copypaste_cotonet/png "" "" "" dr-cp-cot
lanza Cotonet synth results/tables/dose_inpaint_cotonet.csv loco "$DOSE" \
      gen/samples/inpaint_cotonet/png "" "" "" dr-inp-cot
lanza Cotonet synth results/tables/dose_crops_cotonet.csv loco "$DOSE" \
      gen/samples/cotonet/png "" "" "" dr-crops-cot
lanza Cotonet synth results/tables/dose_frames_cotonet.csv loco "$DOSE" \
      gen/samples/frames_cotonet/png "" "" "" dr-frm-cot

echo "== 3/4 clases de la cola: copiar-pegar sin fuga por fold (--synth-per-fold)"
lanza LeafMiner synth results/tables/dose_copypaste_LeafMiner.csv loco "$DOSE_Q" \
      "" copypaste "" "$CP" dr-cp-lm
lanza Aphid synth results/tables/dose_copypaste_Aphid.csv loco "$DOSE_Q" \
      "" copypaste "C1 C2 C3" "$CP" dr-cp-aph

echo "== 4/4 baselines no generativos: remuestreo real y mixup"
lanza Cotonet repeat results/tables/baseline_repeat_Cotonet.csv both "$DOSE_Q" \
      "" "" "" "" bl-rep-cot
lanza Cotonet mixup results/tables/baseline_mixup_Cotonet.csv both "1" \
      "" "" "" "" bl-mix-cot
lanza LeafMiner repeat results/tables/baseline_repeat_LeafMiner.csv loco "$DOSE_Q" \
      "" "" "" "" bl-rep-lm
lanza LeafMiner mixup results/tables/baseline_mixup_LeafMiner.csv loco "1" \
      "" "" "" "" bl-mix-lm
lanza Aphid repeat results/tables/baseline_repeat_Aphid.csv loco "$DOSE_Q" \
      "" "" "C1 C2 C3" "" bl-rep-aph
lanza Aphid mixup results/tables/baseline_mixup_Aphid.csv loco "1" \
      "" "" "C1 C2 C3" "" bl-mix-aph

echo
echo "== cola"
squeue -u "$USER" -o "%.8i %.14j %.8T %.10M %R"
