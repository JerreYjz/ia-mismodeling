#!/bin/bash
# Cosmic-shear TATT Fisher FoB on the TATT-stitched truth, every cut, extra starts, 4 at a time.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_ts.txt" 4 > run_ts.log 2>&1
echo "TS DONE $(date)" >> run_ts.log
