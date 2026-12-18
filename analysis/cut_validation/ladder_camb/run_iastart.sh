#!/bin/bash
# Fisher of step 2, cosmic shear TATTz at K0 = 0.8, with the reference IA fit started at the
# minimizer's best IA (A2_8 = +1.48 instead of the reference's -1.83).
cd "$(dirname "$0")"
bash ../run_fisher_jobs.sh "$PWD/jobs_iastart.txt" 1 > logs/run_iastart.log 2>&1
echo ALL DONE >> logs/run_iastart.log
