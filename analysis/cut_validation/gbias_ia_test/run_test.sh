#!/bin/bash
# The whole test: yaml files, job list, fits (N at a time, default 4), checks, figure.
# Fits already in results.json are skipped, so it can be restarted.
#   bash run_test.sh [N] > run_test.log 2>&1
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/Users/yijiezhu/miniconda/envs/cocoa/bin/python
bash "$HERE/cocoa_python.sh" "$HERE/make_yamls.py" 2>/dev/null | grep wrote
$PY "$HERE/make_jobs.py"
bash "$HERE/../run_fisher_jobs.sh" "$HERE/jobs.txt" "${1:-4}"
$PY "$HERE/check_fits.py"
$PY "$HERE/plots/fob_gbias_ia/make_data.py" && $PY "$HERE/plots/fob_gbias_ia/plot_fob_gbias_ia.py"
echo "TEST DONE"
