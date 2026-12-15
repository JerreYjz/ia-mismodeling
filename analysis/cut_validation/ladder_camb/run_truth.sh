#!/bin/bash
# Waits for the z = 4 direct P_dI (analysis/pgi_direct/run_z4.sh), then builds the final truth
# (build_truth.py), the galaxy terms (make_galaxy.py) and the data vectors (make_data.py).
# The fits (run_ladder.sh) are started by hand after the truth checks are looked at.
#   nohup bash run_truth.sh > logs/run_truth.log 2>&1 &
HERE="$(cd "$(dirname "$0")" && pwd)"
PGI="$HERE/../../pgi_direct"
ts() { date "+%F %T"; }
echo "$(ts) waiting for $PGI/data/pgi_sn14_f4.json and run_z4.sh to exit"
while [ ! -f "$PGI/data/pgi_sn14_f4.json" ] || pgrep -f "bash run_z4.sh" >/dev/null; do
  if ! pgrep -f "bash run_z4.sh" >/dev/null && [ ! -f "$PGI/data/pgi_sn14_f4.json" ]; then
    echo "$(ts) run_z4.sh exited without pgi_sn14_f4.json: stopping"; exit 1
  fi
  sleep 120
done
echo "$(ts) z = 4 P_dI present: $(tail -2 "$PGI/logs/run_z4.log" | tr '\n' ' ')"
cd "$HERE"
for s in build_truth.py make_galaxy.py make_data.py; do
  echo "$(ts) $s"
  OMP_NUM_THREADS=8 bash ../gbias_ia_test/cocoa_python.sh "$HERE/$s" > "logs/${s%.py}.log" 2>&1 || { echo "$(ts) $s FAILED"; exit 1; }
  grep -v '^\[' "logs/${s%.py}.log" | grep -E '^z |step|wrote|S8|xi_' | cut -c1-200
done
echo "$(ts) TRUTH DONE"
