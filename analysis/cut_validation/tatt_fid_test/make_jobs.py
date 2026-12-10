#!/usr/bin/env python3
"""Job lines of the TATT test (step 1) for ../run_fisher_jobs.sh: NLA and TATT
with linear bias fitted to the TATT fiducial data vector (make_fid_dv.py).

    cs    xi_+- cut at K0
    2x2   gamma_t cut at K0, w at 0.2 (lens bin 8 at 0.15)
    3x2   xi_+- cut at K0, gamma_t at 0.2, w as 2x2

Every fit: Fisher only (linear shift, flat priors as Gaussians), Planck-width
priors on n_s, Omega_b h^2, H0 (--cmb), m held at 0 (--fix-m), Delta z free
with N(0, 0.002), b1 free in [0.4, 4] with the reference at B1_FLAM (--flamb1),
the reference IA fit started at the injected values (--ia-start).
--min writes jobs_min.txt instead: the minimizer (no --fisher-only) for the
(probe, model, K0) given as arguments, e.g. cs:NLA:0.2.

    python make_jobs.py            -> jobs.txt
    python make_jobs.py --min cs:NLA:0.2 3x2:NLA:0.3   -> jobs_min.txt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "fid_dv_tatt.npz")
K0 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
START = {"NLA": "2,0.8", "TATT": "2,0.8,1,0.8,1"}     # the injected values (make_fid_dv.IA_TRUE)
GT_3X2 = 0.2


def line(probe, model, K, fisher=True):
    out = os.path.join(HERE, "results.json" if fisher else "results_min.json")
    return (f"--data {DATA} --fix-m --flamb1 --cmb --out {out} --probe {probe}"
            + (f" --gt {GT_3X2:g}" if probe == "3x2" else "") + " --w 0.2 --w8 0.15"
            + (" --fisher-only" if fisher else "") + f" --ia-start {START[model]} {model} {K:g} TATTfid")


def main():
    if "--min" in sys.argv:
        rows = [line(p, m, float(k), fisher=False)
                for p, m, k in (a.split(":") for a in sys.argv[sys.argv.index("--min") + 1:])]
        name = "jobs_min.txt"
    else:
        rows = [line(p, m, K) for m in ("NLA", "TATT") for p in ("cs", "2x2", "3x2") for K in K0]
        name = "jobs.txt"
    open(os.path.join(HERE, name), "w").write("\n".join(rows) + "\n")
    print(len(rows), "jobs in", name)


if __name__ == "__main__":
    main()
