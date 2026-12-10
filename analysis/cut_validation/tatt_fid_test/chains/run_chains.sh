#!/bin/bash
# The six MCMC runs of make_chains.py, two at a time (4 MPI chains each, 1 OpenMP
# thread: 8 processes, about 2 GB each, on the 8 cores and 24 GB of the M3),
# longest first. Each slot runs its queue in order; logs in logs/<name>.log.
#   bash run_chains.sh > logs/run_chains.log 2>&1
HERE="$(cd "$(dirname "$0")" && pwd)"
source ~/miniconda/etc/profile.d/conda.sh
conda activate cocoa
cd ~/cocoa/Cocoa && source start_cocoa.sh >/dev/null 2>&1
export OMP_NUM_THREADS=1
mkdir -p "$HERE/logs"

run_queue() {
  for name in "$@"; do
    echo "$(date '+%F %T') start $name"
    mpirun -n 4 --oversubscribe cobaya-run "$HERE/yaml/$name.yaml" > "$HERE/logs/$name.log" 2>&1
    echo "$(date '+%F %T') end $name (exit $?)"
  done
}

run_queue TATT_3x2_k0p2 NLA_3x2_k0p2 NLA_cs_k0p2 &
run_queue TATT_2x2_gt0p25 NLA_2x2_gt0p25 TATT_cs_k0p2 &
wait
echo "$(date '+%F %T') ALL DONE"
