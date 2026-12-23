#!/bin/bash
# Why one evaluation takes 11 to 16 s on Puma (0.24 to 0.30 s on the Mac): profile.py on A1_3x2 in three
# settings at once (16 cores, about 10 min):
#   a  as the preflight: OMP 1, tensorflow threads 1
#   b  the same, plus OMP_WAIT_POLICY=passive (no spinning OpenMP threads)
#   c  OMP 1 with tensorflow's thread variables unset
#   sbatch profile.slurm     output: /xdisk/timeifler/yijiezhu/ladder_runs/tatt_projection_profile/
#SBATCH --job-name=tatt_proj_prof
#SBATCH --account=timeifler
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_timeifler
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4gb
#SBATCH --time=00:40:00
#SBATCH --output=/xdisk/timeifler/yijiezhu/ladder_runs/tatt_projection_profile_%j.out
set -u
HPC_DIR=${HPC_DIR:-/xdisk/timeifler/yijiezhu/ia_mismodeling/analysis/cut_validation/tatt_projection/hpc}
export RUN_TAG=profile
source "$HPC_DIR/config.sh"
mkdir -p "$RUN_ROOT"
activate_cocoa || { echo "cocoa activation failed"; exit 1; }
DDIR="$COCOA_DIR/projects/roman_real/data"
for f in proj_A1_3x2.dataset proj_A1.modelvector proj_3x2_k0p2.mask; do
  [ -f "$DDIR/$f" ] || cp "$PROJ/data/$f" "$DDIR/$f"
done
Y="$RUN_ROOT/A1_3x2.yaml"
sed -e "s#@REPO@#$REPO#g" -e "s#@COCOA@#$COCOA_DIR#g" -e "s#@OUT@#$RUN_ROOT#g" "$PROJ/yaml/A1_3x2.yaml" > "$Y"
echo "$(date '+%F %T') node $(hostname), $(nproc) usable CPUs; load: $(cat /proc/loadavg)"
export TF_CPP_MIN_LOG_LEVEL=2
cd "$COCOA_DIR"
( export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
  python "$HPC_DIR/profile.py" "$Y" a > "$RUN_ROOT/a.log" 2>&1 ) &
( export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_WAIT_POLICY=passive
  python "$HPC_DIR/profile.py" "$Y" b > "$RUN_ROOT/b.log" 2>&1 ) &
( export OMP_NUM_THREADS=1; unset TF_NUM_INTRAOP_THREADS TF_NUM_INTEROP_THREADS
  python "$HPC_DIR/profile.py" "$Y" c > "$RUN_ROOT/c.log" 2>&1 ) &
sleep 60; echo "$(date '+%F %T') after 1 min, load: $(cat /proc/loadavg)"; top -b -n 1 -u "$USER" | head -25
wait
for v in a b c; do
  echo "=== $v"; grep -E "^\[$v\]|^ *[a-zA-Z_.0-9]+ *: *[0-9.e-]+ s|Average evaluation time" "$RUN_ROOT/$v.log"
done
echo "$(date '+%F %T') done"
