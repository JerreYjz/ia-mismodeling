#!/bin/bash
# The 32 minimizer fits of the non-Limber ladder (jobs/min.tsv) and nothing else: no Fisher fit.
# Submit on Puma from any folder:   sbatch <this folder>/ladder_nonlimber_min.slurm
#
# One job, 64 cores: 32 fits at once with 2 threads each, so every fit starts at once and the job lasts as
# long as the longest fit. Results go into the same run as the Fisher fits (run tag nonlimber_v1):
#   /xdisk/timeifler/yijiezhu/ladder_runs/nonlimber_v1/min/<id>.json, logs/min/<id>.log, state/min/
#   merged/results_step{1,2,3}_min.json, and merged/status.json with both lists.
# Resubmitting resumes (finished minimizers are skipped).
#
# Time: on Puma the Fisher fits took 1.55 times their Limber time (median) and up to 3.8 times for step 3
# 2x2pt TATT/TATTzp; the longest minimizers (step 3 2x2pt TATTz and TATTzp at K0 0.8, 6 h Limber on the
# Mac) may then take about 23 h. Hence 72 h, and SLOWDOWN 4 for the time guard (no fit is started that
# could not finish).
#SBATCH --job-name=nl_min
#SBATCH --account=timeifler
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=72:00:00
#SBATCH --output=/xdisk/timeifler/yijiezhu/ladder_runs/nonlimber_v1/logs/slurm/nl_min_%j.out
set -u
HPC_DIR=/xdisk/timeifler/yijiezhu/ia_mismodeling/analysis/cut_validation/ladder_camb_nonlimber/hpc
export RUN_TAG=nonlimber_v1 SLOWDOWN=4
source "$HPC_DIR/config.sh"
MIN="$CV/ladder_camb_nonlimber/jobs/min.tsv"

# only minimizers: stop if the list holds a Fisher-only line or is not the 32 fits
if grep -q -- "--fisher-only" "$MIN" || [ "$(wc -l < "$MIN" | tr -d ' ')" != 32 ]; then
  echo "jobs/min.tsv is not the 32 minimizer fits: nothing started"; exit 1
fi
echo "$(date '+%F %T') job ${SLURM_JOB_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} cores, list min only (32 minimizers)"
echo "CV=$CV"
echo "COCOA_DIR=$COCOA_DIR"
echo "RUN_ROOT=$RUN_ROOT"

# preflight on this node: inputs, flock, and the shipped data reproduced here (about 1 minute)
( activate_cocoa && OMP_NUM_THREADS=$THREADS_PER_FIT python "$HPC_DIR/preflight.py" ) \
  > "$RUN_ROOT/logs/preflight_${SLURM_JOB_ID}_min.log" 2>&1
pf=$?
grep -E '^\[|PREFLIGHT' "$RUN_ROOT/logs/preflight_${SLURM_JOB_ID}_min.log"
[ $pf -eq 0 ] || { echo "preflight failed: no fit started"; exit 1; }

bash "$HPC_DIR/run_queue.sh" min

# merge both lists again, so status.json keeps the Fisher rows next to the minimizers
( activate_cocoa >/dev/null 2>&1 && python "$HPC_DIR/merge_results.py" fisher,min )
