#!/bin/bash
# Step-3 Fisher fits with the b2 bounds of every lens bin at +-20 (wide_b2.py), one after the other.
cd "$(dirname "$0")"
W=20; n=0
for job in "3x2|NLA|0.15" "3x2|NLAzp|0.35" "3x2|TATTz|0.2"; do
  IFS='|' read -r p m k <<< "$job"
  args=$(grep -- "--probe $p .* $m $k FLAMnlbEB" jobs_step3.txt | sed 's/results_step3.json/results_step3_wideb2.json/')
  n=$((n+1))
  bash ../gbias_ia_test/cocoa_python.sh "$PWD/wide_b2.py" $W $args > "logs/wide_b2_$n.log" 2>&1
  echo "$job exit $? $(date)"
done
