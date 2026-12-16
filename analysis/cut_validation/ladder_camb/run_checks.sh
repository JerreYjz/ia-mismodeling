#!/bin/bash
# Checks of the finished ladder: (1) step-3 Fisher fits with b2 in [-20, 20] (wide_b2.py), three at a time;
# (2) bounded minimizers near FoB 0.3 for steps 3 and 2 (jobs_step23_min.txt), four at a time.
cd "$(dirname "$0")"
W=20; n=0
for job in "3x2|NLA|0.15" "3x2|NLAzp|0.35" "3x2|TATTz|0.2"; do
  IFS='|' read -r p m k <<< "$job"
  args=$(grep -- "--probe $p .* $m $k FLAMnlbEB" jobs_step3.txt | sed 's/results_step3.json/results_step3_wideb2.json/')
  n=$((n+1))
  bash ../gbias_ia_test/cocoa_python.sh "$PWD/wide_b2.py" $W $args > "logs/wide_b2_$n.log" 2>&1 &
done
wait
echo "wide b2 done $(date)"
bash ../run_fisher_jobs.sh "$PWD/jobs_step23_min.txt" 4 > logs/run_step23_min.log 2>&1
echo "minimizers done $(date): $(grep -c 'pts, chi2 ref' logs/run_step23_min.log) fits"
