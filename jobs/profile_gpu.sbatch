#!/usr/bin/env bash
#SBATCH --job-name=lld-profile
#SBATCH --partition=gpuMin
#SBATCH --chdir=/slurm/home/adriancr/lemon-leaf-disease-generation
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=/slurm/home/adriancr/lemon-leaf-disease-generation/logs/%x-%j.out
# Perfilado de recursos ANTES de encolar el barrido. Mide, sobre el fold C5 y el arma que
# ya sabemos que funciona (copiar-pegar, r=1):
#   - coste de construir la caché a 224 px (una sola vez para todos los jobs siguientes)
#   - imágenes/s y VRAM con batch 64 / 128 / 256 en una L4 (gpuMin), no en una H100
#   - utilización real de la GPU cada 2 s (jobs/gpu_monitor.sh)
# El resultado decide partición, --mem, --cpus y batch del barrido. Nada se encola antes.
source jobs/common_prelude.sh
exec 2>&1
set -u

MON=logs/gpu-${SLURM_JOB_ID}.csv
bash jobs/gpu_monitor.sh "$MON" &
MONPID=$!
trap 'kill $MONPID 2>/dev/null || true' EXIT

"$PY" -c "import torch; print('GPU', torch.cuda.get_device_name(0), '| torch', torch.__version__)"

COMMON="--target Cotonet --arm synth --synth gen/samples/copypaste_cotonet/png \
        --protocol loco --campaigns C5 --ratios 0 1 --seeds 42 --epochs 3 --profile"

echo "== caché del dataset real a 224 px (se reutiliza en todos los jobs)"
time "$PY" src/gen/eval_synthetic.py $COMMON --bs 64 --out results/tables/profile_bs64.csv

for bs in 128 256; do
  echo "== bs=$bs"
  time "$PY" src/gen/eval_synthetic.py $COMMON --bs "$bs" \
       --out "results/tables/profile_bs${bs}.csv"
done

echo "== control de sanidad: 6 épocas y bs=128, debe reproducir acc≈0,71 y recall≈0,97"
"$PY" src/gen/eval_synthetic.py --target Cotonet --arm synth \
    --synth gen/samples/copypaste_cotonet/png --protocol loco --campaigns C5 \
    --ratios 1 --seeds 42 --epochs 6 --bs 128 --profile \
    --out results/tables/profile_control.csv

kill $MONPID 2>/dev/null || true
sleep 1
echo "== uso de GPU"
"$PY" src/gen/gpu_report.py "$MON" || true
echo "== tiempos e imágenes/s"
"$PY" - <<'EOF'
import glob
import pandas as pd
rows = []
for f in sorted(glob.glob("results/tables/profile_bs*.csv")):
    d = pd.read_csv(f)
    d = d[d.ratio == 1.0]
    rows.append({"fichero": f.split("/")[-1], "bs": int(d.bs.iloc[0]),
                 "img_s": round(d.imgs_per_s.mean(), 1),
                 "t_train_s": round(d.t_train_s.mean(), 1),
                 "acc": round(d.accuracy.mean(), 3),
                 "rec_cotonet": round(d.target_recall.mean(), 3)})
print(pd.DataFrame(rows).to_string(index=False))
EOF
echo "[$(date -Is)] ok profile"
