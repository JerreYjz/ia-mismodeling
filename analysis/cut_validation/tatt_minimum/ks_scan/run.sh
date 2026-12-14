#!/bin/bash
# Stitch-scale scan: every job of jobs.txt, 4 at a time (fisher_minimize.py --fisher-only)
cd "$(dirname "$0")"
bash ../../run_fisher_jobs.sh "$PWD/jobs.txt" 4 > run.log 2>&1
echo "KS SCAN DONE $(date)" >> run.log
