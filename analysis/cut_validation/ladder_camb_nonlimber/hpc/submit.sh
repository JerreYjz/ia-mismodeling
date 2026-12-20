#!/bin/bash
# Submit the non-Limber ladder: ONE sbatch call.
#
#   bash submit.sh                     every fit (lists fisher and min) on 1 node
#   bash submit.sh --nodes 2           the same on 2 nodes sharing the queue (a 2-element array)
#   bash submit.sh --lists fisher      only the Fisher fits
#   bash submit.sh --test              the 4-fit test list on 8 cores for 1 hour (setup check)
#   bash submit.sh --status            no submission: the merged status of the run so far
#
# Submitting again after a stop (time limit, failure) resumes the run: finished fits are skipped,
# claims of dead jobs are released. RETRY_FAILED=1 bash submit.sh also reruns failed fits.
set -u
HPC_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$HPC_DIR/config.sh"
LISTS=fisher,min
NODES=1
CPUS=$NODE_CPUS
TIME=$WALLTIME
while [ $# -gt 0 ]; do
  case "$1" in
    --nodes) NODES="$2"; shift 2 ;;
    --lists) LISTS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --test) LISTS=test; CPUS=8; TIME=01:00:00; export RUN_TAG=test RUN_ROOT="$(dirname "$RUN_ROOT")/test"; shift ;;
    --status) source "$HPC_DIR/config.sh"; activate_cocoa >/dev/null 2>&1; python "$HPC_DIR/merge_results.py" "$LISTS"
              cat "$RUN_ROOT/merged/status.txt" | head -60; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
mkdir -p "$RUN_ROOT/logs/slurm"
# one job per run tag at a time, unless FORCE=1 (to add a node to a running run on purpose:
# the claims keep two jobs from running the same fit)
JOBNAME="nl_$RUN_TAG"
if [ -z "${FORCE:-}" ] && [ -n "$(squeue -u "$USER" -h -n "$JOBNAME" -o %i 2>/dev/null)" ]; then
  echo "a job named $JOBNAME is already queued or running:"; squeue -u "$USER" -n "$JOBNAME"
  echo "not submitting (FORCE=1 bash submit.sh ... adds another one)"; exit 1
fi
# sbatch --export separates variables by commas: LISTS travels with "+" (fisher+min) and the
# job turns it back (ladder_nonlimber.slurm). A comma here once dropped the min list (2026-12-19).
ARRAY=""
[ "$NODES" -gt 1 ] && ARRAY="--array=1-$NODES"
echo "submitting $LISTS: $NODES node(s) x $CPUS cores, $TIME, results in $RUN_ROOT"
sbatch --job-name="$JOBNAME" --account="$SLURM_ACCOUNT" --partition="$SLURM_PARTITION" --qos="$SLURM_QOS" \
       --cpus-per-task="$CPUS" --mem-per-cpu="$MEM_PER_CPU" --time="$TIME" $ARRAY \
       --output="$RUN_ROOT/logs/slurm/%x_%A_%a.out" \
       --export=ALL,HPC_DIR="$HPC_DIR",LISTS="$(echo "$LISTS" | tr ',' '+')",RUN_TAG="$RUN_TAG",RUN_ROOT="$RUN_ROOT",CV="$CV",COCOA_DIR="$COCOA_DIR" \
       "$HPC_DIR/ladder_nonlimber.slurm"
