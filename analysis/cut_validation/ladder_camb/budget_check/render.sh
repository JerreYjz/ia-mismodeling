#!/bin/bash
set -eu
cd "$(dirname "$0")"
export MPLCONFIGDIR="$PWD/cache/mpl" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
mkdir -p cache/mpl
export IA_FONTS="$(python -c 'import matplotlib;print(matplotlib.get_data_path()+"/fonts/ttf")')"
python plot.py
"${REPORT_PYTHON:-python}" report.py
pdftoppm -scale-to 1024 -png ../../../../notes/ia_budget_checked/ia_budget_checked.pdf cache/page
