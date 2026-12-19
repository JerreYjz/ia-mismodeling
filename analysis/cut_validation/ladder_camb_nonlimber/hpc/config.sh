# Settings of the non-Limber ladder runs: the only file to edit for a new machine.
# Sourced by run_queue.sh, preflight.sh and ladder_nonlimber.slurm (bash 3.2 compatible).

# --- where things are -----------------------------------------------------------------------
# On UA HPC (any node that sees /xdisk/timeifler) the cluster paths apply, elsewhere the Mac's.
if [ -d /xdisk/timeifler ]; then ON_HPC=1; else ON_HPC=0; fi
# The repository's analysis/cut_validation folder (fisher_minimize.py lives here).
if [ -z "${CV:-}" ]; then
  if [ "$ON_HPC" = 1 ]; then
    CV=/xdisk/timeifler/yijiezhu/ia_mismodeling/analysis/cut_validation
  else
    CV="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
  fi
fi
# Cocoa's root folder (start_cocoa.sh, projects/roman_real, external_modules/code/CAMB).
if [ -z "${COCOA_DIR:-}" ]; then
  if [ "$ON_HPC" = 1 ]; then
    COCOA_DIR=/xdisk/timeifler/yijiezhu/cocoa_ia/Cocoa
  else
    COCOA_DIR=$HOME/cocoa/Cocoa
  fi
fi
# Where a run writes its results, logs and queue state (one folder per run tag).
RUN_TAG=${RUN_TAG:-nonlimber_v1}
if [ -z "${RUN_ROOT:-}" ]; then
  if [ "$ON_HPC" = 1 ]; then
    RUN_ROOT=/xdisk/timeifler/yijiezhu/ladder_runs/$RUN_TAG
  else
    RUN_ROOT="$CV/ladder_camb_nonlimber/runs/$RUN_TAG"
  fi
fi

# --- the cocoa environment --------------------------------------------------------------------
activate_cocoa() {
  # conda's and Cocoa's activation scripts read unset variables: no "set -u" while they run
  case $- in *u*) _nounset=1; set +u ;; *) _nounset=0 ;; esac
  if [ "$ON_HPC" = 1 ]; then
    # as /xdisk/timeifler/yijiezhu/cocoa_demo/Cocoa/mcmc.sbatch on Puma
    source ~/.bashrc
    conda activate cocoa
  else
    source ~/miniconda/etc/profile.d/conda.sh
    conda activate cocoa
  fi
  cd "$COCOA_DIR" || return 1
  source start_cocoa.sh >/dev/null 2>&1
  [ "$_nounset" = 1 ] && set -u
  # one OpenMP pool per fit; BLAS single threaded (the fits' matrices are small)
  export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
  # no thread binding: Cocoa's set_installation_options.sh exports OMP_PROC_BIND=close, which on
  # Linux pins the threads of every fit to the first cores of the allocation (all workers on the
  # same 2 cores: 4 test fits ran 3.7 times slow on Puma, 2026-12-19); macOS ignores it
  export OMP_PROC_BIND=false
  unset OMP_PLACES GOMP_CPU_AFFINITY
  # OpenMPI on Puma fails on UCX/InfiniBand without these (no MPI is used, but cobaya imports mpi4py)
  export OMPI_MCA_pml=ob1 OMPI_MCA_btl=vader,tcp,self
}

# --- the worker pool --------------------------------------------------------------------------
THREADS_PER_FIT=${THREADS_PER_FIT:-2}       # OpenMP threads of one fit (the Limber ladder used 2)

# --- Slurm (UA HPC, Puma) ----------------------------------------------------------------------
SLURM_ACCOUNT=${SLURM_ACCOUNT:-timeifler}
SLURM_PARTITION=${SLURM_PARTITION:-high_priority}
SLURM_QOS=${SLURM_QOS:-user_qos_timeifler}
NODE_CPUS=${NODE_CPUS:-94}                  # cores a job can get on one Puma node: 96 minus 2 kept for the system (CoreSpecCount 2), 515 GB
MEM_PER_CPU=${MEM_PER_CPU:-4gb}
WALLTIME=${WALLTIME:-24:00:00}
# non-Limber time / Limber time of one fit (test_nonlimber.py: 1.2 per model evaluation on the Mac),
# times a margin for slower cores: used only by the time guard of run_queue.sh
SLOWDOWN=${SLOWDOWN:-3}

export CV COCOA_DIR RUN_TAG RUN_ROOT THREADS_PER_FIT SLOWDOWN
