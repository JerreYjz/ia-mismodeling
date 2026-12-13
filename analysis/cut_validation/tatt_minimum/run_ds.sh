#!/bin/bash
# Cosmic-shear NLA and TATT Fisher FoB on the data-stitched truth, every cut, 4 at a time

cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_ds.txt" 4 > run_ds.log 2>&1
echo "DS DONE $(date)" >> run_ds.log
