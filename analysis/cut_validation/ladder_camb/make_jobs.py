#!/usr/bin/env python3
"""Job lines for ../run_fisher_jobs.sh: the IA bias ladder, steps 1 to 3, rerun with CAMB
(fisher_minimize --camb) on the data of make_data.py. Every flag as the earlier runs
(../tatt_fid_test/make_jobs.py, ../ladder_ds/make_jobs.py):

    step 1  NLA, TATT on cosmolike's TATT (data/fid_dv_step1.npz); cs, 2x2pt, 3x2pt;
            the reference IA fit started at the injected values (--ia-start)
    step 2  NLA, NLAz, NLAzp, TATT, TATTz, TATTzp on the FLAMINGO truth with linear bias;
            cs, 2x2pt, 3x2pt; TATT with --extra-starts
    step 3  the same models with --oneloop (b2 free per lens bin in [-5, 5]) on step 3's data
            (measured nonlinear galaxy bias); 2x2pt, 3x2pt
    cuts    cs and 3x2pt: xi_+- at K0 (3x2pt gamma_t at 0.2); 2x2pt: gamma_t at K0;
            w at 0.2, lens bin 8 at 0.15
Fisher only (linear shift, flat priors as Gaussians), --cmb, --fix-m, Delta z of the 8 source bins
free with N(0, 0.002) (lens Delta z = source Delta z), b1 free in [0.4, 4] from B1_FLAM (--flamb1),
b_TA in [-2, 2]. --min P:M:K ... writes jobs_min.txt instead (the bounded minimizer, no --fisher-only,
for step S given by --step S).

    python make_jobs.py   -> jobs_step1.txt, jobs_step2.txt, jobs_step3.txt
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
K0 = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8]
ORDER = ["TATTzp", "TATTz", "NLAzp", "NLAz", "TATT", "NLA"]     # slow fits first
START = {"NLA": "2,0.8", "TATT": "2,0.8,1,0.8,1"}               # step 1: the injected values
LABEL = {1: "TATTfid", 2: "FLAMlinbEB", 3: "FLAMnlbEB"}


def line(step, probe, model, K, fisher=True):
    data = os.path.join(HERE, "data", f"fid_dv_step{step}.npz")
    out = os.path.join(HERE, f"results_step{step}.json" if fisher else f"results_step{step}_min.json")
    return (f"--camb --data {data}" + (" --oneloop" if step == 3 else "") + f" --fix-m --flamb1 --cmb --out {out}"
            + f" --probe {probe}" + (" --gt 0.2" if probe == "3x2" else "") + " --w 0.2 --w8 0.15"
            + (f" --ia-start {START[model]}" if step == 1 else "")
            + (" --extra-starts" if model == "TATT" and step > 1 else "")
            + (" --fisher-only" if fisher else "") + f" {model} {K:g} {LABEL[step]}")


def main():
    if "--min" in sys.argv:
        step = int(sys.argv[sys.argv.index("--step") + 1])
        args = sys.argv[sys.argv.index("--min") + 1:]
        args = args[:args.index("--step")] if "--step" in args else args
        rows = [line(step, p, m, float(k), fisher=False) for p, m, k in (a.split(":") for a in args)]
        open(os.path.join(HERE, f"jobs_step{step}_min.txt"), "w").write("\n".join(rows) + "\n")
        print(len(rows), "minimizer jobs")
        return
    plan = {1: (["TATT", "NLA"], ("3x2", "2x2", "cs")), 2: (ORDER, ("3x2", "2x2", "cs")), 3: (ORDER, ("3x2", "2x2"))}
    for step, (models, probes) in plan.items():
        rows = [line(step, p, m, K) for m in models for p in probes for K in K0]
        name = os.path.join(HERE, f"jobs_step{step}.txt")
        open(name, "w").write("\n".join(rows) + "\n")
        print(len(rows), "jobs in", name)


if __name__ == "__main__":
    main()
