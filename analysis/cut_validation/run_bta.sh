#!/bin/bash
# TATT, TATTz and TATTzp of steps 2 and 3 with b_TA in [-2, 2] (was [0, 2]), Fisher only,
# into flam_linb_test/results_dd_bta.json and flam_nlb_test/results_bta.json.
cd "$(dirname "$0")"
bash run_fisher_jobs.sh "$PWD/flam_linb_test/jobs_dd_bta.txt" 4 > flam_linb_test/run_dd_bta.log 2>&1
bash run_fisher_jobs.sh "$PWD/flam_nlb_test/jobs_bta.txt" 4 > flam_nlb_test/run_bta.log 2>&1
echo "BTA RERUN DONE $(date)"
