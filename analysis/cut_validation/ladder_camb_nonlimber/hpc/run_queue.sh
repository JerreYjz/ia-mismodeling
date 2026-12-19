#!/bin/bash
# A pool of workers that runs the fits of one or more job lists (jobs/<list>.tsv), longest first.
#
#   bash run_queue.sh [--dry-run] [--workers N] LIST[,LIST...]
#
# Any number of these may run at once, on one machine or on many nodes sharing $RUN_ROOT: a fit is
# claimed by an atomic mkdir, so it runs once. A run that stops (time limit, node failure) is resumed
# by starting run_queue.sh again: finished fits are skipped and claims of dead owners are released.
#
# Layout under $RUN_ROOT (config.sh):
#   <list>/<id>.json         the fit's results (fisher_minimize --out; one file per fit)
#   logs/<list>/<id>.log     its full output, with a header (command, host, start, end, exit code)
#   state/<list>/claim/<id>  taken (owner file inside: slurm job or local pid, host)
#   state/<list>/done/<id>   finished (seconds, host, end time)
#   state/<list>/failed/<id> exited with an error (skipped until RETRY_FAILED=1)
#
# Environment: THREADS_PER_FIT (default 2), SLOWDOWN (non-Limber time / Limber time, used only by
# the time guard: a fit is not started if SLOWDOWN x its Limber time exceeds the time left in the
# Slurm allocation), RETRY_FAILED=1 (clear failed/ first).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/config.sh"

DRY=0
NW=""
while [ $# -gt 1 ]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --workers) NW="$2"; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
LISTS="${1:?usage: run_queue.sh [--dry-run] [--workers N] LIST[,LIST...]}"

JOBS="$CV/ladder_camb_nonlimber/jobs"
NCPU=${SLURM_CPUS_PER_TASK:-$( (nproc 2>/dev/null || sysctl -n hw.ncpu) | head -1)}
NW=${NW:-$(( NCPU / THREADS_PER_FIT ))}
[ "$NW" -ge 1 ] || NW=1
if [ -n "${SLURM_JOB_ID:-}" ]; then
  OWNER="slurm:${SLURM_JOB_ID}"
else
  OWNER="local:$$"
fi
ts() { date "+%F %T"; }

# --- the combined queue, longest first --------------------------------------------------------
QUEUE="$(mktemp "${TMPDIR:-/tmp}/ladder_queue.XXXXXX")"
for L in $(echo "$LISTS" | tr ',' ' '); do
  [ -f "$JOBS/$L.tsv" ] || { echo "no job list $JOBS/$L.tsv"; exit 2; }
  awk -F'\t' -v L="$L" 'NF >= 3 {print L "\t" $0}' "$JOBS/$L.tsv"
  mkdir -p "$RUN_ROOT/$L" "$RUN_ROOT/logs/$L" "$RUN_ROOT/state/$L/claim" "$RUN_ROOT/state/$L/done" "$RUN_ROOT/state/$L/failed"
done | sort -t "$(printf '\t')" -k3,3nr > "$QUEUE"
NJOB=$(wc -l < "$QUEUE" | tr -d ' ')

# --- the time guard -----------------------------------------------------------------------------
DEADLINE=0
if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null; then
  left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -1)   # [D-]HH:MM:SS or MM:SS
  secs=$(echo "$left" | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if (n>=3) s+=3600*$(n-2); if (n>=4) s+=86400*$(n-3); print s}')
  [ -n "$secs" ] && DEADLINE=$(( $(date +%s) + secs - 300 ))
fi

# --- release claims of owners that are gone -----------------------------------------------------
alive() {   # owner string -> 0 if it still runs
  case "$1" in
    slurm:*) id="${1#slurm:}"; [ "$id" = "${SLURM_JOB_ID:-}" ] && return 0
             command -v squeue >/dev/null || return 0
             [ -n "$(squeue -h -j "${id%%_*}" 2>/dev/null)" ] ;;
    local:*) kill -0 "${1#local:}" 2>/dev/null ;;
    *) return 1 ;;
  esac
}
for L in $(echo "$LISTS" | tr ',' ' '); do
  [ "${RETRY_FAILED:-0}" = 1 ] && rm -f "$RUN_ROOT/state/$L/failed/"* 2>/dev/null
  for c in "$RUN_ROOT/state/$L/claim/"*; do
    [ -d "$c" ] || continue
    o=$(awk '{print $1}' "$c/owner" 2>/dev/null)
    if ! alive "$o"; then echo "$(ts) releasing stale claim $(basename "$c") of $o"; rm -rf "$c"; fi
  done
done

echo "$(ts) $OWNER on $(hostname): $NJOB jobs in $LISTS, $NW workers x $THREADS_PER_FIT threads, results in $RUN_ROOT"
if [ "$DRY" = 1 ]; then
  n=0
  while IFS="$(printf '\t')" read -r L id est a; do
    st="todo"
    [ -e "$RUN_ROOT/state/$L/done/$id" ] && st="done"
    [ -e "$RUN_ROOT/state/$L/failed/$id" ] && st="failed"
    data=$(echo "$a" | sed "s|{CV}|$CV|g" | awk '{for (i=1;i<NF;i++) if ($i=="--data") print $(i+1)}')
    [ -f "$data" ] || st="$st, MISSING DATA $data"
    n=$((n + 1))
    [ "$n" -le 3 ] && echo "  cd $COCOA_DIR && OMP_NUM_THREADS=$THREADS_PER_FIT python $CV/fisher_minimize.py $(echo "$a" | sed "s|{CV}|$CV|g; s|{OUT}|$RUN_ROOT|g")"
    printf "  %-6s %-24s %6.2f h (Limber)  %s\n" "$L" "$id" "$(echo "$est" | awk '{print $1/3600}')" "$st"
  done < "$QUEUE"
  rm -f "$QUEUE"
  exit 0
fi

activate_cocoa || { echo "cannot enter $COCOA_DIR"; exit 1; }
export OMP_NUM_THREADS=$THREADS_PER_FIT
GIT=$(git -C "$CV" rev-parse --short HEAD 2>/dev/null)

run_one() {   # list id est args
  L=$1; id=$2; est=$3; a=$4
  log="$RUN_ROOT/logs/$L/$id.log"
  cmd="python $CV/fisher_minimize.py $(echo "$a" | sed "s|{CV}|$CV|g; s|{OUT}|$RUN_ROOT|g")"
  out=$(echo "$cmd" | awk '{for (i=1;i<NF;i++) if ($i=="--out") print $(i+1)}')
  mkdir -p "$(dirname "$out")"
  t0=$(date +%s)
  { echo "# id $id  list $L  owner $OWNER  host $(hostname)  repo $GIT"
    echo "# start $(ts)  threads $OMP_NUM_THREADS  Limber time ${est} s"
    echo "# cd $COCOA_DIR && $cmd"; } > "$log"
  (cd "$COCOA_DIR" && $cmd) >> "$log" 2>&1
  rc=$?
  t1=$(date +%s)
  echo "# end $(ts)  exit $rc  seconds $((t1 - t0))" >> "$log"
  if [ $rc -eq 0 ] && [ -s "$out" ]; then
    echo "$((t1 - t0)) $(hostname) $(ts) $OWNER" > "$RUN_ROOT/state/$L/done/$id"
    echo "$(ts) done   $L $id $((t1 - t0)) s"
  else
    echo "exit $rc $(hostname) $(ts) $OWNER" > "$RUN_ROOT/state/$L/failed/$id"
    echo "$(ts) FAILED $L $id exit $rc (log $log)"
  fi
  rm -rf "$RUN_ROOT/state/$L/claim/$id"
}

worker() {
  while IFS="$(printf '\t')" read -r L id est a; do
    S="$RUN_ROOT/state/$L"
    [ -e "$S/done/$id" ] && continue
    [ -e "$S/failed/$id" ] && continue
    if [ "$DEADLINE" -gt 0 ]; then
      need=$(echo "$est $SLOWDOWN" | awk '{printf "%d", $1*$2}')
      [ $(( $(date +%s) + need )) -gt "$DEADLINE" ] && continue      # would not finish: leave it
    fi
    mkdir "$S/claim/$id" 2>/dev/null || continue                       # someone else has it
    echo "$OWNER $(hostname) worker $1" > "$S/claim/$id/owner"
    [ -e "$S/done/$id" ] && { rm -rf "$S/claim/$id"; continue; }       # finished meanwhile
    run_one "$L" "$id" "$est" "$a"
  done < "$QUEUE"
}

for w in $(seq 1 "$NW"); do
  worker "$w" &
  sleep 2          # stagger the CAMB and cosmolike start-ups
done
wait
rm -f "$QUEUE"
for L in $(echo "$LISTS" | tr ',' ' '); do
  nd=$(ls "$RUN_ROOT/state/$L/done" | wc -l | tr -d ' ')
  nf=$(ls "$RUN_ROOT/state/$L/failed" | wc -l | tr -d ' ')
  nt=$(wc -l < "$JOBS/$L.tsv" | tr -d ' ')
  echo "$(ts) $L: $nd of $nt done, $nf failed"
done
python "$HERE/merge_results.py" "$LISTS"
echo "$(ts) QUEUE FINISHED ($OWNER)"
