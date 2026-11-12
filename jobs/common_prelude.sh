# Preámbulo compartido por los tres jobs de la auditoría C1. Se hace `source`
# desde cada .sbatch: no lleva líneas #SBATCH, así que no puede romper el parser.
# Submit from the repository root (sbatch jobs/<name>.sbatch), so $PWD is the repo.
set -euo pipefail

if [ ! -f src/audit/common.py ]; then
  echo "ERROR: $PWD no es la raíz del proyecto (falta src/audit/common.py)" >&2
  exit 2
fi

export PYTHONPATH="$PWD/src/audit:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"

PY="${PY:-python3}"   # set PY=/path/to/python to use another interpreter
if [ ! -x "$PY" ]; then
  echo "ERROR: no existe el intérprete $PY" >&2
  exit 2
fi

echo "[$(date -Is)] host=$(hostname) job=${SLURM_JOB_ID} part=${SLURM_JOB_PARTITION} cpus=${SLURM_CPUS_PER_TASK:-?} mem=${SLURM_MEM_PER_NODE:-?}MB"
echo "[$(date -Is)] cwd=$PWD"
"$PY" -c "import numpy,pandas,sklearn,PIL; print('numpy',numpy.__version__,'| pandas',pandas.__version__,'| sklearn',sklearn.__version__,'| pillow',PIL.__version__)"
