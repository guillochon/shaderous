#!/bin/bash
# The step-size test (stepscore.py) on one Unity A100: each step size of stepscore.DTS in a
# process of its own, all at once (the rollouts are bound by kernel launches, not by the GPU's
# throughput, so eight share one GPU well), then merged. In the training image
# (~/containers/shaderous-burn.sif), from a checkout in the work folder:
#
#   W=/work/pi_rfisher1_umassd_edu/guilloch_access-ci_org/burn-train   (git clone of the repo)
#   copy the models, stepref.npz and qsetable.npz (for hybrid:) into tools/burn there
#   sbatch --export=ALL,MODELS="hybrid:model_dagger_36a.pt model_dagger_36a.pt" tools/burn/unity/stepscore.sbatch
#
# Writes tools/burn/stepscore-<job>/ (a raw part per model and step, and the logs) and prints the
# merged table at the end of stepscore-<job>.log. BURN_COMPILE=1 would fuse the
# temperature solve with torch.compile, but the image has no g++ for its CPU kernels (2026-11-28).
#SBATCH --job-name=stepscore
#SBATCH --partition=umd-cscdr-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=stepscore-%j.log

set -euo pipefail
W=${W:-/work/pi_rfisher1_umassd_edu/guilloch_access-ci_org/burn-train}
SIF=${SIF:-$HOME/containers/shaderous-burn.sif}
MODELS=${MODELS:?models to score, e.g. "hybrid:model_dagger_36a.pt"}
DTS=${DTS:-1e-6 3e-6 1e-5 3e-5 1e-4 1.2e-4 3e-4 1e-3}
export BURN_COMPILE=${BURN_COMPILE-} PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4
command -v apptainer >/dev/null 2>&1 || module load apptainer/latest

cd "$W/tools/burn"
OUT=stepscore-${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
apptainer exec --nv --bind "$W:$W" "$SIF" bash -c "
  set -e
  [ -f aprox13.py ] && [ -f aprox13_features.py ] || python build_net.py > build_net.log
  for dt in $DTS; do
    python stepscore.py $MODELS --dt \$dt --raw $OUT/part-\$dt.json > $OUT/step-\$dt.log 2>&1 &
  done
  wait
  python stepscore.py --merge $OUT/part-*.json
"
