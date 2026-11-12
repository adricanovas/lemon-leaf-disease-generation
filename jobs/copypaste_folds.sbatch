#!/usr/bin/env bash
#SBATCH --job-name=lld-cpfolds
#SBATCH --partition=cpu
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-7
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
# Copiar-pegar SIN fuga de test, un directorio por fold LOCO: las hojas donantes y los
# fondos excluyen la campaña de test. Lo que no se puede hacer es Cotonet (sólo existe en
# C5): para esa clase el copypaste global es una cota superior, no una receta.
#   gen/samples/copypaste_<Clase>_nocamp<C>/png
source jobs/common_prelude.sh
exec 2>&1

CLASES=( LeafMiner LeafMiner LeafMiner LeafMiner LeafMiner Aphid Aphid Aphid )
CAMPS=(  C1        C2        C3        C4        C5        C1    C2    C3    )
i=${SLURM_ARRAY_TASK_ID}
k=${CLASES[$i]}
c=${CAMPS[$i]}
N=${N:-448}
echo "[$(date -Is)] copypaste estricto: $k sin campaña $c, n=$N"
time "$PY" src/gen/make_copypaste.py --classes "$k" --n "$N" --strict \
    --exclude-campaign "$c" --out "gen/samples/copypaste_${k}_nocamp${c}/png"
echo "[$(date -Is)] ok copypaste $k $c"
