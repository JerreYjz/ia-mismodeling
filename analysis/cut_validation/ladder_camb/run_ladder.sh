#!/bin/bash
# The CAMB rerun of the IA bias ladder: steps 1, 2, 3 in order, Fisher fits 4 at a time (2 threads each).
#   nohup bash run_ladder.sh [steps, default "1 2 3"] > logs/run_ladder.log 2>&1 &
cd "$(dirname "$0")"
for s in ${@:-1 2 3}; do
  echo "$(date '+%F %T') step $s: $(wc -l < jobs_step$s.txt) jobs"
  bash ../run_fisher_jobs.sh "$PWD/jobs_step$s.txt" 4 > "logs/run_step$s.log" 2>&1
  echo "$(date '+%F %T') step $s done: $(grep -c 'pts, chi2 ref' logs/run_step$s.log) fits, $(grep -c -E 'Error|Traceback' logs/run_step$s.log) errors"
done
echo "LADDER CAMB DONE $(date)"
