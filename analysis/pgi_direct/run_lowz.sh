#!/bin/bash
# Direct P_dI (dark matter x galaxy shapes) below z = 1.5, where no
# dark-matter grid existed. For each snapshot, one after another:
#   1. matter_cross.py stream <sn>   every dark-matter particle of the full
#      snapshot onto NGP count grids (folds 1, 4, 16), streamed from the
#      FLAMINGO server, about 5.5 h; 30-min checkpoints, restarted on failure
#   2. matter_cross.py power <sn>    P_mm, P_gm, P_gg (PS_matter/)
#   3. measure_pgi.py <sn> 1,4       P_mE, P_hE and the rest (data/pgi_sn<sn>_f<fold>.json)
# z = 1 goes first so it can be checked against z = 1.5 before the rest.
#
# Battery guard as in flamingo/extraction/run_matter_cross.sh: below LOW
# percent the streamer is paused (SIGSTOP), above HIGH it resumes.
# caffeinate keeps the Mac awake.
#
#   nohup bash run_lowz.sh > logs/run_lowz.log 2>&1 &
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
EXTR="$HOME/cocoa/ia_mismodeling/flamingo/extraction"
source ~/miniconda/etc/profile.d/conda.sh; conda activate cocoa
cd ~/cocoa/Cocoa && source start_cocoa.sh >/dev/null 2>&1
export OMP_NUM_THREADS=4
# sn -> z: 58 1.0, 63 0.75, 66 0.6, 68 0.5, 70 0.4, 72 0.3, 74 0.2, 76 0.1, 78 0
SNAPSHOTS=(58 63 66 68 70 72 74 76 78)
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
