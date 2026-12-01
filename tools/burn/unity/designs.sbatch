#!/bin/bash
# Network design experiments on one Unity A100: several designs trained from scratch side by side
# on the same data and schedule (train.py, all of data/), then each scored alone and inside the
# hybrid step (score.py, plain and with BURN_OFFTABLE=1). In the training image, from the checkout
# in the work folder (see rounds.sbatch):
#
#   sbatch --export=ALL,TAG=d1,DESIGNS="flow2f:128:4:0 flow2f:256:4:0" tools/burn/unity/designs.sbatch
#
# DESIGNS: arch:width:depth:seed[:lr] per run (train.py's arch, width, depth, seed and learning
# rate, default 2e-3: at 2e-3 a 256x4 flow2f never learned, loss 4.4 at step 70000). STEPS: training
# steps (default 200000; a round's fine-tune is 30000). BURN_SAVE_EVERY (train.py) keeps checkpoints. The rest is a round's variant a (hard 4,
# rel 0.3, fresh 0.2, aux 1, logw 1, resw 0.3, no unroll, teacher, overshoot or slope terms). Models: tools/burn/model_design_<TAG>_<design>.pt;
# logs beside them; the scores at the end of designs-<job>.log.
#SBATCH --job-name=burn-designs
#SBATCH --partition=umd-cscdr-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=designs-%j.log

set -uo pipefail
W=${W:-/work/pi_rfisher1_umassd_edu/guilloch_access-ci_org/burn-train}
SIF=${SIF:-$HOME/containers/shaderous-burn.sif}
TAG=${TAG:?tag}
DESIGNS=${DESIGNS:?designs}
STEPS=${STEPS:-200000}
command -v apptainer >/dev/null 2>&1 || module load apptainer/latest
cd "$W/tools/burn"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { apptainer exec --nv --bind "$W:$W" "$SIF" env PYTHONIOENCODING=utf-8 "$@"; }

models=()
pids=()
for d in $DESIGNS; do
  IFS=: read -r arch width depth seed lr <<< "$d"
  lr=${lr:-2e-3}
  m=model_design_${TAG}_${arch}_${width}x${depth}_s${seed}_lr${lr}.pt
  models+=("$m")
  echo "$(date +%T) start $m"
  run python -u train.py "$STEPS" "$width" "$depth" 4 "$m" 0.3 0.2 "$arch" 1 - 0 "$lr" 1 0.3 "$seed" - 0 0 0 \
    > "${m%.pt}.log" 2>&1 &
  pids+=($!)
done
fail=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then echo "$(date +%T) FAILED ${models[$i]}: $(tail -n 3 "${models[$i]%.pt}.log")"; fail=1; fi
done
done_models=()
for m in "${models[@]}"; do [ -f "$m" ] && done_models+=("$m"); done
echo "$(date +%T) trained: ${done_models[*]}"
[ ${#done_models[@]} -gt 0 ] || exit 1
# SCORE=0: no scoring here. The hybrid's scoring runs its tables on the CPU, an hour of an idle
# GPU for four models: score them in a CPU job instead (unity/cpu.sbatch).
if [ "${SCORE:-1}" = 0 ]; then echo "$(date +%T) not scored (SCORE=0)"; exit $fail; fi
echo "== alone"
run python -u score.py "${done_models[@]}" --json "designs_${TAG}_alone.json"
echo "== inside the hybrid"
run env BURN_OFFTABLE=1 python -u score.py "${done_models[@]}" --json "designs_${TAG}_hybrid.json"
echo "$(date +%T) done"
exit $fail
