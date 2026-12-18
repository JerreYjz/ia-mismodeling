#!/bin/bash
# Minimizers at the three step-2 cuts just above 0.3 by Fisher (jobs_min_next3.txt), all at once (2026-12-18).
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_min_next3.txt" 3 > logs/run_min_next3.log 2>&1
echo "all done $(date)"
