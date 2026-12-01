#!/bin/bash
# Fine-tunes of a trained model inside the hybrid step, on one Unity A100: each run starts from
# INIT and trains on the pairs the hybrid leaves to the surrogate (BURN_OFFTABLE=1, BURN_OFFSHARE
# of each batch, the rest from all pairs), optionally with train.py's unrolled term, which judges
# stretches of several steps where they end so that the model burns alike whatever the step
# (Kushnir's test, stepscore.py). Runs side by side; no new DAgger data (rounds.sbatch collects
# that) and no scoring: step-test them after with stepscore.sbatch (--dependency=afterok:<job>).
# From the checkout in the work folder (see rounds.sbatch), INIT in tools/burn:
#
#   sbatch --export=ALL,TAG=h1,INIT=model_design_r2_flow2fr_128x10_s0_lr7e-4.pt,RUNS="u0:0 u2:0.02" tools/burn/unity/finetune.sbatch
#
# RUNS: name:unroll[:ns] per run (train.py's unroll weight; BURN_UNROLL_NS, commas as "-", e.g.
# 2-4-8). STEPS (default 30000, a DAgger round's), LR (default 1.75e-4), ARCH (default flow2fr),
# WIDTH x DEPTH (default 128x10), OFFSHARE (default 0.5: share 1 made rounds worse), UNROLL_REL
# (default 1: the unrolled gradient clipped to the single-step one's norm; unclipped it collapsed
# training above weight 0.05). Models: tools/burn/model_ft_<TAG>_<name>.pt, logs beside them.
#SBATCH --job-name=burn-finetune
#SBATCH --partition=umd-cscdr-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=finetune-%j.log

set -uo pipefail
W=${W:-/work/pi_rfisher1_umassd_edu/guilloch_access-ci_org/burn-train}
SIF=${SIF:-$HOME/containers/shaderous-burn.sif}
TAG=${TAG:?tag}
INIT=${INIT:?model to start from}
RUNS=${RUNS:?runs}
STEPS=${STEPS:-30000}
LR=${LR:-1.75e-4}
ARCH=${ARCH:-flow2fr}
SIZE=${SIZE:-128x10}
command -v apptainer >/dev/null 2>&1 || module load apptainer/latest
cd "$W/tools/burn"
[ -f "$INIT" ] || { echo "no model $INIT"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
run() { apptainer exec --nv --bind "$W:$W" "$SIF" env PYTHONIOENCODING=utf-8 BURN_OFFTABLE=1 \
  BURN_OFFSHARE="${OFFSHARE:-0.5}" BURN_UNROLL_REL="${UNROLL_REL:-1}" "$@"; }

width=${SIZE%x*}; depth=${SIZE#*x}
models=()
pids=()
for d in $RUNS; do
  IFS=: read -r name unroll ns <<< "$d"
  ns=${ns:-2-4-8-16-32}
  m=model_ft_${TAG}_${name}.pt
  models+=("$m")
  echo "$(date +%T) start $m (from $INIT, unroll $unroll over ${ns//-/,} steps, lr $LR, $STEPS steps)"
  run env BURN_UNROLL_NS="${ns//-/,}" python -u train.py "$STEPS" "$width" "$depth" 4 "$m" 0.3 0.2 "$ARCH" 1 "$INIT" \
    "$unroll" "$LR" 1 0.3 0 - 0 0 0 > "${m%.pt}.log" 2>&1 &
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
exit $fail
