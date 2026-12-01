#!/bin/bash
# Distillation into the shader's network size on one Unity A100: students trained from scratch
# side by side with a larger teacher (train.py's teacher), by the teacher's steps on nearby
# states (teach) and/or its hidden layers rotated into the student's basis (BURN_FEAT,
# train.py's feature_loss), then each scored alone and inside the hybrid step (score.py). From
# a checkout in the work folder (see rounds.sbatch), the teacher in tools/burn:
#
#   sbatch --export=ALL,TAG=x1,TEACHER=model_design_d3_flow2f_256x4_s0_lr7e-4.pt,RUNS="out:0:last:1 feat:1:last:0" tools/burn/unity/distill.sbatch
#
# RUNS: name:feat:layers:teach[:alpha] per student (BURN_FEAT, BURN_FEAT_LAYERS last|all, train.py's
# teach weight, BURN_FEAT_ALPHA: whitening, default 0). STUDENT: width x depth (default 128x4); STEPS (default 200000); LR (default
# 2e-3); ARCH (default flow2f; flow2fr: residual); INIT: a model to start from (default none: from scratch). The rest as designs.sbatch (a round's variant a, from scratch). Models:
# tools/burn/model_distill_<TAG>_<name>.pt; the scores at the end of distill-<job>.log.
#SBATCH --job-name=burn-distill
#SBATCH --partition=umd-cscdr-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=distill-%j.log

set -uo pipefail
W=${W:-/work/pi_rfisher1_umassd_edu/guilloch_access-ci_org/burn-train}
SIF=${SIF:-$HOME/containers/shaderous-burn.sif}
TAG=${TAG:?tag}
TEACHER=${TEACHER:?teacher model}
RUNS=${RUNS:?runs}
STUDENT=${STUDENT:-128x4}
STEPS=${STEPS:-200000}
LR=${LR:-2e-3}
ARCH=${ARCH:-flow2f}
INIT=${INIT:--}
command -v apptainer >/dev/null 2>&1 || module load apptainer/latest
cd "$W/tools/burn"
[ -f "$TEACHER" ] || { echo "no teacher $TEACHER"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { apptainer exec --nv --bind "$W:$W" "$SIF" env PYTHONIOENCODING=utf-8 "$@"; }

width=${STUDENT%x*}; depth=${STUDENT#*x}
models=()
pids=()
for d in $RUNS; do
  IFS=: read -r name feat layers teach alpha <<< "$d"
  alpha=${alpha:-0}
  m=model_distill_${TAG}_${name}.pt
  models+=("$m")
  echo "$(date +%T) start $m (feat $feat on $layers layers, whitening $alpha, teach $teach, teacher $TEACHER, from $INIT)"
  run env BURN_FEAT="$feat" BURN_FEAT_LAYERS="$layers" BURN_FEAT_ALPHA="$alpha" python -u train.py "$STEPS" "$width" "$depth" 4 "$m" \
    0.3 0.2 "$ARCH" 1 "$INIT" 0 "$LR" 1 0.3 0 "$TEACHER" "$teach" 0 0 > "${m%.pt}.log" 2>&1 &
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
echo "== alone"
run python -u score.py "${done_models[@]}" "$TEACHER" --json "distill_${TAG}_alone.json"
echo "== inside the hybrid"
run env BURN_OFFTABLE=1 python -u score.py "${done_models[@]}" "$TEACHER" --json "distill_${TAG}_hybrid.json"
echo "$(date +%T) done"
exit $fail
