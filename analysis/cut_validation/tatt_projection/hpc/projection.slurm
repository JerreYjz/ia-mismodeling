#!/bin/bash
# The TATT projection chains on UA HPC Puma: ONE array job, 9 array tasks, each one Slurm task of 16 cores.
#   tasks 0-7  one cobaya run each (A1_3x2 A1_2x2 A2_3x2 A2_2x2 B_3x2 B_2x2 C1_3x2 C2_3x2):
#              8 MPI chains x 2 OpenMP threads, R-1 < 0.01 or 40000 samples per chain
#   task 8     the two emulator minimizers of B (8 threads each)
#   tasks 9-10 cosmic shear, A2_cs and B_cs (submit.sh --cs submits only these)
# Submit with submit.sh (it makes the log folder first). Resubmitting resumes every chain from its
# checkpoint and skips finished minimizers.
#
# Time: one evaluation 0.24 to 0.30 s on the Mac (1 thread); Puma cores ran the ladder 1.8 to 2.1 times
# slower, so about 0.3 to 0.4 s with 2 threads. 40000 samples per chain at 25 to 30% acceptance is
# about 150000 evaluations, 15 to 20 h; runs that reach R-1 < 0.01 earlier stop earlier.
#SBATCH --job-name=tatt_proj
#SBATCH --account=timeifler
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --array=0-8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=72:00:00
set -u
HPC_DIR=${HPC_DIR:-/xdisk/timeifler/yijiezhu/ia_mismodeling/analysis/cut_validation/tatt_projection/hpc}
source "$HPC_DIR/config.sh"
RUN=${RUN_NAMES[$SLURM_ARRAY_TASK_ID]}
mkdir -p "$RUN_ROOT/logs"
echo "$(date '+%F %T') job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}: $RUN"
bash "$HPC_DIR/run_task.sh" "$RUN" > "$RUN_ROOT/logs/$RUN.log" 2>&1
rc=$?
tail -5 "$RUN_ROOT/logs/$RUN.log"
exit $rc
