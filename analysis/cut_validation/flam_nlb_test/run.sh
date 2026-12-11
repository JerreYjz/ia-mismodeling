#!/bin/bash
# Step 3: Fisher fits with one-loop bias, then TATT extra starts.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs.txt" 4 > run_fisher.log 2>&1
bash ../run_fisher_jobs.sh "$PWD/jobs_xs.txt" 4 > run_xs.log 2>&1
echo "STEP3 DONE $(date)"
