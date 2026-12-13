#!/bin/bash
# After run_ds.sh: per-bin amplitudes (NLAzp, TATTzp) on the data-stitched truth, then the shift maps
# of the data-stitch references (basins.py) for the noise propagation (noise_ds.py).
cd "$(dirname "$0")"
until grep -q "DS DONE" run_ds.log; do sleep 20; done
bash ../run_fisher_jobs.sh "$PWD/jobs_ds_zp.txt" 4 > run_ds_zp.log 2>&1 &
bash ../gbias_ia_test/cocoa_python.sh "$PWD/basins.py" --data "$PWD/data/fid_dv_data_stitch.npz" \
    --results "$PWD/results_ds.json" --results-nla "$PWD/results_ds.json" --label ds > basins_ds.log 2>&1
/Users/yijiezhu/miniconda/envs/cocoa/bin/python noise_ds.py > noise_ds.log 2>&1
wait
echo "ZP DONE $(date)" >> run_ds_zp.log
