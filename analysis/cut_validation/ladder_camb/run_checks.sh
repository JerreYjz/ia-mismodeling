#!/bin/bash
# Bounded minimizers near FoB 0.3 for steps 3 and 2 (jobs_step23_min.txt), four at a time.
# The test of the b2 bounds is run_wide_b2.sh.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_step23_min.txt" 4 > logs/run_step23_min.log 2>&1
echo "minimizers done $(date): $(grep -c 'pts, chi2 ref' logs/run_step23_min.log) fits"
