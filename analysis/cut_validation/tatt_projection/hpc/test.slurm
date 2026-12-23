#!/bin/bash
# Setup check of the projection runs (submit.sh --test): every preflight (8 chain yamls and the
# minimizers' fisher_minimize setup), then A1_3x2 with 8 MPI chains capped at 100 samples each.
# Run tag "test": nothing is written into the real run's folder.
#SBATCH --account=timeifler
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=01:00:00
set -u
HPC_DIR=${HPC_DIR:-/xdisk/timeifler/yijiezhu/ia_mismodeling/analysis/cut_validation/tatt_projection/hpc}
export RUN_TAG=test
source "$HPC_DIR/config.sh"
mkdir -p "$RUN_ROOT/logs"
fail=0
for r in "${RUN_NAMES[@]}"; do
  PREFLIGHT_ONLY=1 bash "$HPC_DIR/run_task.sh" "$r" > "$RUN_ROOT/logs/preflight_$r.log" 2>&1 || fail=1
  grep -h "^\[\|PREFLIGHT\|failed" "$RUN_ROOT/logs/preflight_$r.log"
done
[ $fail = 0 ] || { echo "TEST FAILED at a preflight: see $RUN_ROOT/logs/preflight_*.log"; exit 1; }
rm -rf "$RUN_ROOT/chains/A1_3x2"    # the test's own chain only (run tag test): start fresh, no resume
MAX_SAMPLES=100 bash "$HPC_DIR/run_task.sh" A1_3x2 > "$RUN_ROOT/logs/A1_3x2.log" 2>&1
rc=$?
tail -15 "$RUN_ROOT/logs/A1_3x2.log"
grep -h "Average evaluation time" "$RUN_ROOT/logs/A1_3x2.log" | sort -u
[ $rc = 0 ] && echo "TEST PASSED" || echo "TEST FAILED (cobaya-run exit $rc)"
