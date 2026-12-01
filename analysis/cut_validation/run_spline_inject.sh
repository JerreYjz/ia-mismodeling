#!/bin/bash
# make_spline_inject_figures.py, in the cocoa environment (2 OpenMP threads).
#   bash run_spline_inject.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
source ~/miniconda/etc/profile.d/conda.sh
conda activate cocoa
cd ~/cocoa/Cocoa && source start_cocoa.sh >/dev/null 2>&1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
python "$HERE/make_spline_inject_figures.py" 2>&1 | grep -v -i "classy\|class with\|EuclidEmulator\|power spectra, though\|NOTICE\|^ *$"
