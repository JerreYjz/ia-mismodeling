#!/bin/bash
# Submit the TATT projection chains on Puma: ONE sbatch call.
#
#   bash submit.sh --test     run tag "test": every preflight (8 runs + the minimizer setup), then a
#                             100-sample chain of A1_3x2 with 8 MPI chains; 16 cores, 1 h
#   bash submit.sh            the full array (9 tasks x 16 cores, 72 h), run tag v1
#   bash submit.sh --cs       only the two cosmic shear chains (array tasks 9 and 10), run tag v1
#   bash submit.sh --status   no submission: progress of every chain (from cobaya's progress files)
set -u
HPC_DIR="$(cd "$(dirname "$0")" && pwd)"
case "${1:-}" in
  --test)   export RUN_TAG=test ;;
  --status) export RUN_TAG=${RUN_TAG:-v1} ;;
  ""|--cs)  export RUN_TAG=${RUN_TAG:-v1} ;;
  *) echo "unknown option $1"; exit 2 ;;
esac
source "$HPC_DIR/config.sh"

if [ "${1:-}" = --status ]; then
  squeue -u "$USER" -n tatt_proj,tatt_proj_test 2>/dev/null
  for r in "${RUN_NAMES[@]}"; do
    [ "$r" = min ] && continue
    d="$RUN_ROOT/chains/$r"
    if ls "$d/$r".[0-9]*.txt >/dev/null 2>&1; then
      n=$(for f in "$d/$r".[0-9]*.txt; do grep -vc '^#' "$f"; done | tr '\n' ' ')
      last=$(grep -v '^#' "$d/$r.progress" 2>/dev/null | tail -1 | awk '{printf "acceptance %s, R-1 %s", $3, $4}')
      echo "$r: accepted per chain: $n ${last:-(no R-1 check yet)}"
    else echo "$r: no samples yet"; fi
  done
  for f in "$RUN_ROOT"/min/*.json; do [ -f "$f" ] && echo "minimizer done: $(basename "$f")"; done
  exit 0
fi

mkdir -p "$RUN_ROOT/logs/slurm"
if [ -n "$(squeue -u "$USER" -h -n "tatt_proj" -o %i 2>/dev/null)" ] && [ "$RUN_TAG" != test ]; then
  echo "a tatt_proj job is already queued or running:"; squeue -u "$USER" -n tatt_proj; exit 1
fi
if [ "$RUN_TAG" = test ]; then
  sbatch --job-name=tatt_proj_test --time=01:00:00 \
         --output="$RUN_ROOT/logs/slurm/%x_%A.out" \
         --export=ALL,HPC_DIR="$HPC_DIR",RUN_TAG=test "$HPC_DIR/test.slurm"
elif [ "${1:-}" = --cs ]; then           # r2u31n2 ran A1_2x2 20 times slow (2026-12-22)
  sbatch --array=9-10 --exclude=r2u31n2 --output="$RUN_ROOT/logs/slurm/%x_%A_%a.out" \
         --export=ALL,HPC_DIR="$HPC_DIR",RUN_TAG="$RUN_TAG" "$HPC_DIR/projection.slurm"
else
  sbatch --output="$RUN_ROOT/logs/slurm/%x_%A_%a.out" \
         --export=ALL,HPC_DIR="$HPC_DIR",RUN_TAG="$RUN_TAG" "$HPC_DIR/projection.slurm"
fi
