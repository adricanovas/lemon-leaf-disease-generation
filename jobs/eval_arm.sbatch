#!/usr/bin/env bash
#SBATCH --job-name=lld-evalsyn
#SBATCH --partition=gpuUltra
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
# Evaluación de un arma (synth | repeat | mixup) parametrizada por entorno, para no
# multiplicar .sbatch: se lanza con `--export=ALL` desde jobs/submit_dose.sh.
# OJO: las variables llevan prefijo LLD_ a propósito. El wrapper de preflight del clúster
# define en el entorno del job nombres genéricos (LLD_OUT es el suyo, con el texto del informe),
# así que un `LLD_OUT=${LLD_OUT:-...}` acaba escribiendo el CSV en un directorio inexistente.
#   LLD_TARGET    clase objetivo (Cotonet)
#   LLD_ARM       synth | repeat | mixup
#   LLD_SYNDIR    directorio de sintéticas (sólo LLD_ARM=synth); por defecto el de Cotonet
#   LLD_OUT       CSV de salida
#   LLD_TAG       si se pasa, activa --synth-per-fold con ese prefijo
#   LLD_RATIOS / LLD_SEEDS / LLD_PROTO / LLD_CAMPAIGNS  listas separadas por espacios
#   LLD_EPOCHS / LLD_EXTRA  opcionales (humo)
source jobs/common_prelude.sh
exec 2>&1   # el traceback de python al mismo .out
"$PY" -c "import torch; print('GPU', torch.cuda.get_device_name(0))"

LLD_TARGET=${LLD_TARGET:-Cotonet}
LLD_ARM=${LLD_ARM:-synth}
LLD_OUT=${LLD_OUT:-results/tables/synth_eval_${LLD_ARM}_${LLD_TARGET}.csv}
ARGS=( --target "$LLD_TARGET" --arm "$LLD_ARM" --out "$LLD_OUT" )
[ -n "${LLD_SYNDIR:-}" ]    && ARGS+=( --synth "$LLD_SYNDIR" )
[ -n "${LLD_TAG:-}" ]       && ARGS+=( --synth-tag "$LLD_TAG" --synth-per-fold )
[ -n "${LLD_RATIOS:-}" ]    && ARGS+=( --ratios $LLD_RATIOS )
[ -n "${LLD_SEEDS:-}" ]     && ARGS+=( --seeds $LLD_SEEDS )
[ -n "${LLD_PROTO:-}" ]     && ARGS+=( --protocol $LLD_PROTO )
[ -n "${LLD_CAMPAIGNS:-}" ] && ARGS+=( --campaigns $LLD_CAMPAIGNS )
[ -n "${LLD_EPOCHS:-}" ]    && ARGS+=( --epochs "$LLD_EPOCHS" )
[ -n "${LLD_EXTRA:-}" ]     && ARGS+=( $LLD_EXTRA )
case "$LLD_OUT" in
  results/*) ;;
  *) echo "ERROR: LLD_OUT inesperado: '$LLD_OUT'" >&2; exit 2 ;;
esac
echo "[$(date -Is)] eval_synthetic ${ARGS[*]}"
time "$PY" src/gen/eval_synthetic.py "${ARGS[@]}"
echo "[$(date -Is)] ok eval_arm"
