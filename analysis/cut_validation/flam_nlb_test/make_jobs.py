#!/usr/bin/env python3
"""Job lines of step 3 for ../run_fisher_jobs.sh: NLA, TATT and their per-bin
variants with cosmolike's one-loop galaxy bias fitted to the step-3 data vector
(FLAMINGO IA with FLAMINGO's nonlinear galaxy bias, make_fid_dv.py).

    models  NLA, NLAz, NLAzp, TATT, TATTz, TATTzp, each with --oneloop:
            b2 free per lens bin in [-5, 5], b_s2 = -4/7 (b1 - 1), b3 = b1 - 1
    2x2     gamma_t cut at K0, w at 0.2 (lens bin 8 at 0.15)
    3x2     xi_+- cut at K0, gamma_t at 0.2, w as 2x2
Cosmic shear has no galaxy term: its data and models are those of the step-2
rerun (../flam_linb_test/results_dd.json).

Every fit as steps 1 and 2: Fisher only, --cmb, --fix-m, Delta z free with
N(0, 0.002), b1 free in [0.4, 4] with the reference at B1_FLAM (--flamb1); the
reference fit frees the IA parameters and b2 (b2 starting from Lazeyras' b2(b1)).
--xs writes jobs_xs.txt: TATT with --extra-starts at every cut.
--min writes jobs_min.txt: the minimizer for the (probe, model, K0) given, e.g. 3x2:NLA:0.3.

    python make_jobs.py         -> jobs.txt
    python make_jobs.py --xs    -> jobs_xs.txt
    python make_jobs.py --min 3x2:NLA:0.3 ...  -> jobs_min.txt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "fid_dv_flam_nlb.npz")
K0 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
GT_3X2 = 0.2
TRUTH = "FLAMnlb"      # a label only: --data sets the data vector


def line(probe, model, K, fisher=True, extra=""):
    out = os.path.join(HERE, "results.json" if fisher else "results_min.json")
    return (f"--data {DATA}{extra} --oneloop --fix-m --flamb1 --cmb --out {out} --probe {probe}"
            + (f" --gt {GT_3X2:g}" if probe == "3x2" else "") + " --w 0.2 --w8 0.15"
            + (" --fisher-only" if fisher else "") + f" {model} {K:g} {TRUTH}")


def main():
    if "--xs" in sys.argv:
        rows = [line(p, "TATT", K, extra=" --extra-starts") for p in ("3x2", "2x2") for K in K0]
        name = "jobs_xs.txt"
    elif "--min" in sys.argv:
        rows = [line(p, m, float(k), fisher=False)
                for p, m, k in (a.split(":") for a in sys.argv[sys.argv.index("--min") + 1:])]
        name = "jobs_min.txt"
    else:
        order = ["TATTzp", "TATTz", "NLAzp", "NLAz", "TATT", "NLA"]    # slow fits first
        rows = [line(p, m, K) for m in order for p in ("3x2", "2x2") for K in K0]
        name = "jobs.txt"
    open(os.path.join(HERE, name), "w").write("\n".join(rows) + "\n")
    print(len(rows), "jobs in", name)


if __name__ == "__main__":
    main()
