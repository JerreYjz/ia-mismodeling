#!/usr/bin/env python3
"""Job lines of step 2 for ../run_fisher_jobs.sh: NLA, TATT and their per-bin
variants with linear bias fitted to the FLAMINGO data vector with linear bias
on the dark matter (make_fid_dv.py).

    models  NLA, NLAz, NLAzp, TATT, TATTz, TATTzp (fisher_minimize.IA)
    cs      xi_+- cut at K0
    2x2     gamma_t cut at K0, w at 0.2 (lens bin 8 at 0.15)
    3x2     xi_+- cut at K0, gamma_t at 0.2, w as 2x2

Every fit as step 1 (tatt_fid_test/make_jobs.py): Fisher only (linear shift,
flat priors as Gaussians), Planck-width priors on n_s, Omega_b h^2, H0
(--cmb), m held at 0 (--fix-m), Delta z free with N(0, 0.002), b1 free in
[0.4, 4] with the reference at B1_FLAM (--flamb1). The reference IA fit starts
at fisher_minimize.IA_START (no injected IA values exist for FLAMINGO), with
the restarts fisher_minimize does for the per-bin models.
--min writes jobs_min.txt instead: the minimizer for the (probe, model, K0)
given as arguments, e.g. cs:NLA:0.2.
--xs writes jobs_xs.txt: TATT with --extra-starts (three more starts of the
reference, lowest chi2 kept; key suffix |xs) at every cut, into results.json.
--nobeta writes jobs_nobeta.txt: the (probe, model, K0) given as arguments on
the data without the dark-matter factor beta (data/fid_dv_flam_linb_nobeta.npz,
FLAMINGO IA with linear bias on total matter), into results_nobeta.json.

    python make_jobs.py            -> jobs.txt
    python make_jobs.py --min cs:NLA:0.2 3x2:NLA:0.3   -> jobs_min.txt
    python make_jobs.py --xs                           -> jobs_xs.txt
    python make_jobs.py --nobeta 2x2:NLA:0.2           -> jobs_nobeta.txt
--dd (with any of the above) uses the data vector with dark matter in GI and
gm (data/fid_dv_flam_linb_dd.npz, make_fid_dv_dd.py) and writes jobs_dd*.txt
into results_dd*.json, e.g. python make_jobs.py --dd --xs -> jobs_dd_xs.txt.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "fid_dv_flam_linb.npz")
K0 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
MODELS = ["NLA", "NLAz", "NLAzp", "TATT", "TATTz", "TATTzp"]
GT_3X2 = 0.2
TRUTH = "FLAMlinb"     # a label only: --data sets the data vector


DATA_NOBETA = os.path.join(HERE, "data", "fid_dv_flam_linb_nobeta.npz")


DD = "--dd" in sys.argv
if DD:
    DATA = os.path.join(HERE, "data", "fid_dv_flam_linb_dd.npz")
TAG = "_dd" if DD else ""


def line(probe, model, K, fisher=True, extra="", data=None, out=None):
    data = data or DATA
    out = out or os.path.join(HERE, f"results{TAG}.json" if fisher else f"results{TAG}_min.json")
    return (f"--data {data}{extra} --fix-m --flamb1 --cmb --out {out} --probe {probe}"
            + (f" --gt {GT_3X2:g}" if probe == "3x2" else "") + " --w 0.2 --w8 0.15"
            + (" --fisher-only" if fisher else "") + f" {model} {K:g} {TRUTH}")


def main():
    if "--xs" in sys.argv:
        rows = [line(p, "TATT", K, extra=" --extra-starts") for p in ("3x2", "2x2", "cs") for K in K0]
        name = f"jobs{TAG}_xs.txt"
    elif "--nobeta" in sys.argv:
        rows = [line(p, m, float(k), data=DATA_NOBETA, out=os.path.join(HERE, "results_nobeta.json"))
                for p, m, k in (a.split(":") for a in sys.argv[sys.argv.index("--nobeta") + 1:])]
        name = "jobs_nobeta.txt"
    elif "--min" in sys.argv:
        rows = [line(p, m, float(k), fisher=False)
                for p, m, k in (a.split(":") for a in sys.argv[sys.argv.index("--min") + 1:] if a != "--dd")]
        name = f"jobs{TAG}_min.txt"
    else:
        # the slow per-bin TATT fits first, so the parallel slots finish together
        order = ["TATTzp", "TATTz", "NLAzp", "NLAz", "TATT", "NLA"]
        rows = [line(p, m, K) for m in order for p in ("3x2", "2x2", "cs") for K in K0]
        name = f"jobs{TAG}.txt"
    open(os.path.join(HERE, name), "w").write("\n".join(rows) + "\n")
    print(len(rows), "jobs in", name)


if __name__ == "__main__":
    main()
