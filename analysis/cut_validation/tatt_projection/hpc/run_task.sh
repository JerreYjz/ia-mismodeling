#!/bin/bash
# One task of the projection runs: a cobaya MCMC run (8 MPI chains) or the two B minimizers.
#
#   bash run_task.sh RUN          RUN one of A1_3x2 A1_2x2 A2_3x2 A2_2x2 B_3x2 B_2x2 C1_3x2 C2_3x2 A2_cs B_cs min
#
# Environment: NPROC (MPI chains, default 8), THREADS (OpenMP threads per chain, default
# $SLURM_CPUS_PER_TASK / NPROC, else 2), MAX_SAMPLES (overrides the yaml's 40000: the test uses 100),
# PREFLIGHT_ONLY=1 (stop after the preflight).
# For a chain run: fills the yaml's paths, puts its data files into Cocoa's roman_real/data, runs
# preflight.py (stops on a mismatch), then mpirun cobaya-run. Rerunning resumes from the checkpoint.
set -u
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HPC_DIR/config.sh"
RUN=$1
# The job is ONE Slurm task with 16 cores and mpirun starts the chains inside it. Node r2u31n2 ran one such
# job 20 times slow (2026-12-22); the preflight's speed limit stops a run on a node like that.
NPROC=${NPROC:-8}
if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then THREADS=${THREADS:-$(( SLURM_CPUS_PER_TASK/NPROC ))}; fi
THREADS=${THREADS:-2}
[ "$THREADS" -ge 1 ] || THREADS=1
mkdir -p "$RUN_ROOT/logs" "$RUN_ROOT/yaml" "$RUN_ROOT/chains" "$RUN_ROOT/min"
echo "$(date '+%F %T') task $RUN on $(hostname): $NPROC x $THREADS cores; REPO=$REPO COCOA_DIR=$COCOA_DIR RUN_ROOT=$RUN_ROOT"
activate_cocoa || { echo "cocoa activation failed"; exit 1; }
python -c "import os; print('usable CPUs', len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count(), 'of', os.cpu_count())"
# fisher_minimize's yaml finds sigma8_from_pk at <Cocoa>/../ia_mismodeling/analysis/theories
LINK="$(dirname "$COCOA_DIR")/ia_mismodeling"
[ -e "$LINK" ] || { ln -s "$REPO" "$LINK" && echo "linked $LINK -> $REPO"; }
# tensorflow (emulmps) and torch (emulbaosn) would otherwise start one thread per core in each chain
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2

if [ "$RUN" = min ]; then
  # the two emulator minimizers of B, side by side, 8 threads each; a finished one is skipped
  export OMP_NUM_THREADS=$(( NPROC*THREADS/2 ))
  CV="$REPO/analysis/cut_validation"
  ( cd "$COCOA_DIR" && python "$HPC_DIR/preflight.py" --fm ) || { echo "preflight failed: nothing started"; exit 1; }
  [ -n "${PREFLIGHT_ONLY:-}" ] && exit 0
  mkdir -p "$RUN_ROOT/logs/min"
  while IFS=$'\t' read -r id args; do
    [ -z "$id" ] && continue
    if [ -s "$RUN_ROOT/min/${id%_min}.json" ]; then echo "$id done before: skipped"; continue; fi
    args=${args//\{CV\}/$CV}
    args=${args//\{OUT\}/$RUN_ROOT}
    echo "$(date '+%F %T') start $id: fisher_minimize.py $args"
    ( cd "$COCOA_DIR" && python "$CV/fisher_minimize.py" $args > "$RUN_ROOT/logs/min/$id.log" 2>&1
      echo "$(date '+%F %T') end $id (exit $?)" ) &
  done < "$PROJ/min.tsv"
  wait
  exit 0
fi

# --- a chain run
[ -f "$PROJ/yaml/$RUN.yaml" ] || { echo "no yaml for $RUN"; exit 1; }
DDIR="$COCOA_DIR/projects/roman_real/data"
# the data files (an atomic rename: tasks sharing a data vector may copy it at the same time)
DATA=$(sed -n 's/^data_file = //p' "$PROJ/data/proj_$RUN.dataset")
MASK=$(sed -n 's/^mask_file = //p' "$PROJ/data/proj_$RUN.dataset")
for f in "proj_$RUN.dataset" "$DATA" "$MASK"; do
  cp "$PROJ/data/$f" "$DDIR/$f.tmp.$$" && mv -f "$DDIR/$f.tmp.$$" "$DDIR/$f" || { echo "copy of $f failed"; exit 1; }
done
# the yaml with this machine's paths (and the test's sample cap)
Y="$RUN_ROOT/yaml/$RUN.yaml"
sed -e "s#@REPO@#$REPO#g" -e "s#@COCOA@#$COCOA_DIR#g" -e "s#@OUT@#$RUN_ROOT#g" "$PROJ/yaml/$RUN.yaml" > "$Y"
if [ -n "${MAX_SAMPLES:-}" ]; then
  sed -i.bak "s#^\(    max_samples:\) .*#\1 $MAX_SAMPLES#" "$Y" && rm -f "$Y.bak"
fi
grep -q "@" "$Y" && grep -n "@REPO@\|@COCOA@\|@OUT@" "$Y" && { echo "unfilled placeholder in $Y"; exit 1; }
grep -n "max_samples" "$Y"

export OMP_NUM_THREADS=1
( cd "$COCOA_DIR" && python "$HPC_DIR/preflight.py" "$RUN" "$Y" ) || { echo "preflight failed: no chain started"; exit 1; }
[ -n "${PREFLIGHT_ONLY:-}" ] && exit 0

export OMP_NUM_THREADS=$THREADS
echo "$(date '+%F %T') start cobaya-run $RUN ($NPROC chains)"
cd "$COCOA_DIR"
if [ "${ON_HPC}" = 1 ]; then
  mpirun -n "$NPROC" --oversubscribe --bind-to none -x OMP_NUM_THREADS -x OMP_PROC_BIND -x TF_NUM_INTRAOP_THREADS \
         -x TF_NUM_INTEROP_THREADS -x OMPI_MCA_pml -x OMPI_MCA_btl cobaya-run "$Y"
else
  mpirun -n "$NPROC" --oversubscribe cobaya-run "$Y"
fi
rc=$?
echo "$(date '+%F %T') end cobaya-run $RUN (exit $rc)"
exit $rc
