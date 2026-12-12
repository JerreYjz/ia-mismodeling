#!/bin/bash
# Control: cosmic-shear TATT Fisher FoB on the NLA stitch at TATT's a1 (amplitude change only), 2 at a time.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_ts_a1only.txt" 2 > run_ts_a1only.log 2>&1
echo "A1ONLY DONE $(date)" >> run_ts_a1only.log
