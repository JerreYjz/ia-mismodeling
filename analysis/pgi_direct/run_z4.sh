#!/bin/bash
# Direct P_dI at z = 4 (sn 14), queued after run_lowz.sh: waits until that
# driver has exited, then runs the same three steps for sn 14 only.
# Everything below the wait is a copy of run_lowz.sh with SNAPSHOTS=(14).
#
#   nohup bash run_z4.sh > logs/run_z4.log 2>&1 &
while pgrep -f "run_lowz.sh" >/dev/null; do sleep 300; done
echo "$(date '+%F %T') run_lowz.sh has exited; starting sn 14"
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EXTR="$HOME/cocoa/ia_mismodeling/flamingo/extraction"
source ~/miniconda/etc/profile.d/conda.sh; conda activate cocoa
cd ~/cocoa/Cocoa && source start_cocoa.sh >/dev/null 2>&1
export OMP_NUM_THREADS=4
# sn 14 = z 4
SNAPSHOTS=(14)
LOW=15
HIGH=25
mkdir -p "$HERE/logs"
ts() { date "+%F %T"; }

guard() {
  local paused=0
  while true; do
    local pct
    pct=$(pmset -g batt | grep -o '[0-9]*%' | tr -d '%')
    if [ "$paused" = 0 ] && [ "$pct" -lt "$LOW" ]; then
      pkill -STOP -f "matter_cross.py" && paused=1 && echo "$(ts) battery $pct%: paused"
    elif [ "$paused" = 1 ] && [ "$pct" -ge "$HIGH" ]; then
      pkill -CONT -f "matter_cross.py" && paused=0 && echo "$(ts) battery $pct%: resumed"
    fi
    sleep 60
  done
}
guard &
GPID=$!
trap 'kill $GPID 2>/dev/null; pkill -CONT -f matter_cross.py' EXIT

for sn in "${SNAPSHOTS[@]}"; do
  L="$HERE/logs"
  if [ -f "$HERE/data/pgi_sn${sn}_f4.json" ]; then
    echo "$(ts) sn $sn already done"; continue
  fi
  cd "$EXTR"
  echo "$(ts) == sn $sn: streaming"
  # a failed stream is restarted from its checkpoint, never skipped
  until caffeinate -i python matter_cross.py stream "$sn" >> "$L/stream_${sn}.log" 2>&1; do
    echo "$(ts) sn $sn: stream FAILED, restarting from the checkpoint in 10 min"; sleep 600
  done
  echo "$(ts) sn $sn: $(tail -1 "$L/stream_${sn}.log")"
  if ! caffeinate -i python matter_cross.py power "$sn" >> "$L/power_${sn}.log" 2>&1; then
    echo "$(ts) sn $sn: power FAILED (see $L/power_${sn}.log)"; continue
  fi
  echo "$(ts) sn $sn: P_mm, P_gm, P_gg done"
  cd "$HERE"
  if caffeinate -i python measure_pgi.py "$sn" 1,4 >> "$L/pgi_${sn}.log" 2>&1; then
    echo "$(ts) sn $sn: P_dI done"
  else
    echo "$(ts) sn $sn: measure_pgi FAILED (see $L/pgi_${sn}.log)"
  fi
done
echo "$(ts) all snapshots finished"
