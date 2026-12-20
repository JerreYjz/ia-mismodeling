#!/bin/bash
# One whole node that works through the shared queue of non-Limber ladder fits.
# Submitted by submit.sh (which sets account, partition, QOS, cores, time, log path and the array);
# every array element is one more node on the same queue. Resubmitting resumes: finished fits are skipped.
#
# Needs in the environment (submit.sh exports them): HPC_DIR (this folder), LISTS (e.g. fisher+min).
#SBATCH --job-name=ladder_nl
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -u
LISTS=$(echo "$LISTS" | tr '+' ',')     # submit.sh sends fisher+min (sbatch --export splits on commas)
echo "$(date '+%F %T') job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname), ${SLURM_CPUS_PER_TASK} cores, lists ${LISTS}"
source "$HPC_DIR/config.sh"
echo "CV=$CV"
echo "COCOA_DIR=$COCOA_DIR"
echo "RUN_ROOT=$RUN_ROOT"

# preflight on this node: inputs, flock, and the shipped data reproduced here (about 1 minute)
( activate_cocoa && OMP_NUM_THREADS=$THREADS_PER_FIT python "$HPC_DIR/preflight.py" ) \
  > "$RUN_ROOT/logs/preflight_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.log" 2>&1
pf=$?
grep -E '^\[|PREFLIGHT' "$RUN_ROOT/logs/preflight_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.log"
[ $pf -eq 0 ] || { echo "preflight failed: no fit started"; exit 1; }

bash "$HPC_DIR/run_queue.sh" "$LISTS"
