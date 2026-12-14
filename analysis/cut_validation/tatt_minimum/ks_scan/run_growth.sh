#!/bin/bash
# z-dependent stitch scale k_s(z) = X/D(z): every job of jobs_growth.txt, 4 at a time, after run.sh has finished
cd "$(dirname "$0")"
until grep -q "KS SCAN DONE" run.log 2>/dev/null; do sleep 30; done
bash ../../run_fisher_jobs.sh "$PWD/jobs_growth.txt" 4 > run_growth.log 2>&1
echo "KS GROWTH DONE $(date)" >> run_growth.log
