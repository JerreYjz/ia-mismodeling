# Settings of the TATT projection chains: the only file to edit for a new machine.
# Sourced by run_task.sh and submit.sh (bash 3.2 compatible).

# On UA HPC (any node that sees /xdisk/timeifler) the cluster paths apply, elsewhere the Mac's.
if [ -d /xdisk/timeifler ]; then ON_HPC=1; else ON_HPC=0; fi
if [ -z "${REPO:-}" ]; then              # the ia_mismodeling repository (or its uploaded inputs)
  if [ "$ON_HPC" = 1 ]; then REPO=/xdisk/timeifler/yijiezhu/ia_mismodeling
  else REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; fi
fi
if [ -z "${COCOA_DIR:-}" ]; then         # Cocoa's root (the copy the non-Limber ladder ran in)
  if [ "$ON_HPC" = 1 ]; then COCOA_DIR=/xdisk/timeifler/yijiezhu/cocoa_ia/Cocoa
  else COCOA_DIR=$HOME/cocoa/Cocoa; fi
fi
RUN_TAG=${RUN_TAG:-v1}
if [ -z "${RUN_ROOT:-}" ]; then          # chains, logs and minimizer results of one run tag
  if [ "$ON_HPC" = 1 ]; then RUN_ROOT=/xdisk/timeifler/yijiezhu/ladder_runs/tatt_projection_$RUN_TAG
  else RUN_ROOT="$REPO/analysis/cut_validation/tatt_projection/runs/$RUN_TAG"; fi
fi
PROJ="$REPO/analysis/cut_validation/tatt_projection"
# the array index -> run (index 8: the two emulator minimizers of B; 9 and 10: cosmic shear, submit.sh --cs)
RUN_NAMES=(A1_3x2 A1_2x2 A2_3x2 A2_2x2 B_3x2 B_2x2 C1_3x2 C2_3x2 min A2_cs B_cs)

activate_cocoa() {
  # conda's and Cocoa's activation scripts read unset variables: no "set -u" while they run
  case $- in *u*) _nounset=1; set +u ;; *) _nounset=0 ;; esac
  if [ "$ON_HPC" = 1 ]; then
    source ~/.bashrc                     # as cocoa_demo/Cocoa/mcmc.sbatch on Puma
    conda activate cocoa
  else
    source ~/miniconda/etc/profile.d/conda.sh
    conda activate cocoa
  fi
  cd "$COCOA_DIR" || return 1
  source start_cocoa.sh >/dev/null 2>&1
  [ "$_nounset" = 1 ] && set -u
  export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  # Cocoa exports OMP_PROC_BIND=close, which on Linux pins every process to the same first cores
  export OMP_PROC_BIND=false
  unset OMP_PLACES GOMP_CPU_AFFINITY
  # OpenMPI on Puma fails on UCX/InfiniBand without these
  export OMPI_MCA_pml=ob1 OMPI_MCA_btl=vader,tcp,self
}

export REPO COCOA_DIR RUN_TAG RUN_ROOT PROJ
