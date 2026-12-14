#!/bin/bash
# The data stitch at its new fiducial k_s = 0.1 h/Mpc (2026-12-14; 0.05 before, results kept as *_ks0.05.json):
# cosmic-shear NLA/TATT and per-bin fits, the TATT minima and the noise spread (run_ds.sh, run_ds_zp.sh), then the
# 3x2pt data vectors and steps 2 and 3 of the IA bias ladder (../ladder_ds). The fits run 4 at a time.
cd "$(dirname "$0")"
bash run_ds.sh
bash run_ds_zp.sh
echo "TM DONE $(date)"
bash ../gbias_ia_test/cocoa_python.sh "$PWD/../ladder_ds/make_fid_dv_ds.py" > ../ladder_ds/make_fid_dv_ds.log 2>&1
bash ../ladder_ds/run.sh > ../ladder_ds/run.log 2>&1
echo "KS01 RERUN DONE $(date)"
