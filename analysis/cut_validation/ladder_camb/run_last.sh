#!/bin/bash
# The last checks (2026-12-17):
#  1. b2 start test (b2_start.py): step-3 3x2pt NLA K0 0.15 Fisher with b2 held at the minimizer's values in the
#     reference fit, bin 8 only and all bins (jobs_b2start.txt, lines 1 and 2), one after the other.
#  2. Minimizers at the six limits that had only a Fisher check (jobs_min_last6.txt), four at a time.
# Both run at once; logs in logs/run_b2start.log and logs/run_min_last6.log.
cd "$(dirname "$0")"
HOLD8="B2_8=1.2146"
HOLDALL="B2_1=-0.1149,B2_2=0.0956,B2_3=0.0702,B2_4=0.0766,B2_5=-0.2532,B2_6=0.0006,B2_7=1.1132,B2_8=1.2146"
(
  n=0
  for hold in "$HOLD8" "$HOLDALL"; do
    n=$((n+1))
    args=$(sed -n "${n}p" jobs_b2start.txt)
    bash ../gbias_ia_test/cocoa_python.sh "$PWD/b2_start.py" "$hold" $args 2>&1 | grep -E 'reference with|pts, chi2 ref|Error|Traceback'
    echo "b2 start test $n exit $? $(date)"
  done
) > logs/run_b2start.log 2>&1 &
bash ../run_fisher_jobs.sh "$PWD/jobs_min_last6.txt" 4 > logs/run_min_last6.log 2>&1
wait
echo "all done $(date)"
