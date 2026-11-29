#!/bin/bash
# A CPU-only burning script (a table build, a reference-network check) on one Unity CPU node, in
# the training image, from the checkout in the work folder (see rounds.sbatch). The scripts pool
# their burns over the CPUs Slurm gives the job (gen_data.workers reads the affinity mask), so
# 64 cores here run 64 reference burns at once against about 14 locally.
#
#   sbatch --export=ALL,SCRIPT=qse_table.py tools/burn/unity/cpu.sbatch [script args...]
#   sbatch --cpus-per-task=128 --export=ALL,SCRIPT=... tools/burn/unity/cpu.sbatch
#
# The log is burn-cpu-<job>.log in the work folder; outputs land in tools/burn as locally.
#SBATCH --job-name=burn-cpu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --output=burn-cpu-%j.log

set -euo pipefail
W=${W:-/work/pi_rfisher1_umassd_edu/guilloch_access-ci_org/burn-train}
SIF=${SIF:-$HOME/containers/shaderous-burn.sif}
SCRIPT=${SCRIPT:?script in tools/burn}
command -v apptainer >/dev/null 2>&1 || module load apptainer/latest
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NUMBA_CACHE_DIR=$W/.numba-cache
cd "$W/tools/burn"
echo "$(date) $SCRIPT $* on $(hostname), $SLURM_CPUS_PER_TASK cpus, $(git -C "$W" log --oneline -1)"
apptainer exec --bind "$W" "$SIF" python "$SCRIPT" "$@"
echo "$(date) done"
