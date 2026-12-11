#!/bin/bash
# Step 2 with dark matter in GI and gm: Fisher, TATT extra starts, minimizer spot checks.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_dd.txt" 4 > run_dd_fisher.log 2>&1
bash ../run_fisher_jobs.sh "$PWD/jobs_dd_xs.txt" 4 > run_dd_xs.log 2>&1
bash ../run_fisher_jobs.sh "$PWD/jobs_dd_min.txt" 4 > run_dd_min.log 2>&1
echo "STEP2 DD DONE $(date)"
