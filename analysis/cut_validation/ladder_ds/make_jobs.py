#!/usr/bin/env python3
"""Job lines for ../run_fisher_jobs.sh: steps 2 and 3 of the IA bias ladder on
the data-stitched truth (make_fid_dv_ds.py), with every flag as the S1D runs
(../flam_linb_test/make_jobs.py --dd, ../flam_nlb_test/make_jobs.py):

    models  NLA, NLAz, NLAzp, TATT, TATTz, TATTzp (b_TA in [-2, 2]); TATT with
            --extra-starts (lowest-chi2 reference of four starts)
    step 2  linear bias; cosmic shear, 2x2pt, 3x2pt
    step 3  --oneloop (b2 free per lens bin in [-5, 5]); 2x2pt, 3x2pt
            (cosmic shear has no galaxy term: step 2's)
    cuts    cs and 3x2pt: xi_+- at K0 (3x2pt gamma_t at 0.2); 2x2pt: gamma_t at K0;
            w at 0.2, lens bin 8 at 0.15
Fisher only, --cmb, --fix-m, Delta z free with N(0, 0.002), b1 free in [0.4, 4]
from B1_FLAM (--flamb1).

    python make_jobs.py   -> jobs_step2.txt, jobs_step3.txt
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
K0 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
ORDER = ["TATTzp", "TATTz", "NLAzp", "NLAz", "TATT", "NLA"]     # slow fits first


def line(step, probe, model, K):
    data = os.path.join(HERE, "data", f"fid_dv_step{step}_ds.npz")
    out = os.path.join(HERE, f"results_step{step}.json")
    return (f"--data {data}" + (" --oneloop" if step == 3 else "") + f" --fix-m --flamb1 --cmb --out {out}"
            + f" --probe {probe}" + (" --gt 0.2" if probe == "3x2" else "") + " --w 0.2 --w8 0.15"
            + (" --extra-starts" if model == "TATT" else "") + f" --fisher-only {model} {K:g}"
            + (" FLAMlinbDS" if step == 2 else " FLAMnlbDS"))


for step, probes in ((2, ("3x2", "2x2", "cs")), (3, ("3x2", "2x2"))):
    rows = [line(step, p, m, K) for m in ORDER for p in probes for K in K0]
    name = os.path.join(HERE, f"jobs_step{step}.txt")
    open(name, "w").write("\n".join(rows) + "\n")
    print(len(rows), "jobs in", name)
