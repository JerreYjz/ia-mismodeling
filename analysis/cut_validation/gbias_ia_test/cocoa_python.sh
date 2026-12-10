#!/bin/bash
# A Python script inside the cocoa environment:  bash cocoa_python.sh script.py [args]
source ~/miniconda/etc/profile.d/conda.sh
conda activate cocoa
cd ~/cocoa/Cocoa && source start_cocoa.sh >/dev/null 2>&1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
python "$@"
