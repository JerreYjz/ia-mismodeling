#!/bin/bash
# The step-3 b_TA rerun fits not finished before the hold of 2026-12-11 17:39.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_bta_rest.txt" 4 > run_bta_rest.log 2>&1
echo "BTA REST DONE $(date)"
