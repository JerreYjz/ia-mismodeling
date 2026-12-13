#!/bin/bash
# Cosmic-shear NLA Fisher FoB on the TATT-stitched truth, every cut, 4 at a time.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_ts_nla.txt" 4 > run_ts_nla.log 2>&1
echo "TS NLA DONE $(date)" >> run_ts_nla.log
