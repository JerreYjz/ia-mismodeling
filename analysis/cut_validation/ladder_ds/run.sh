#!/bin/bash
# Steps 2 and 3 of the IA bias ladder on the data-stitched truth, Fisher fits, 4 at a time.
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_step2.txt" 4 > run_step2.log 2>&1
bash ../run_fisher_jobs.sh "$PWD/jobs_step3.txt" 4 > run_step3.log 2>&1
echo "LADDER DS DONE $(date)"
